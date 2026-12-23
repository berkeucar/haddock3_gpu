"""AI-written synthetic CPU diagnostics. No campaign data, controller or GPU.

Run with -v for the independent checks or --probe to print observations.
The production Cholesky status at singularity can differ between backends.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

FIXTURES = Path(__file__).resolve().parents[3] / "flexref/eval/scripts/cnstad"
with patch.object(sys, "path", [str(FIXTURES), *sys.path]):
    from t_velocity_batch_offline import bm, chain, md, parameters, rates, tad


def points(offset=0., bend=0.):
    # Points 5 -> 4 -> 3 define adjacent hinges. With no bend their
    # axes coincide. Only the first hinge acts on point 4, on its axis.
    return np.array([[-2., 1., 0.], [-2., 0., 0.], [-1., 0., 0.], [0., 0., 0.],
                     [0., 1., 0.], [bend, 2., 0.], [1., 2., 0.], [1., 2., 1.]]) + offset


def jacobian(x):
    """Construct the 24 by 9 Cartesian velocity map directly from points."""
    J = np.zeros((8, 3, 9))
    for i, axis in enumerate(np.eye(3)):
        J[:, :, i] = np.cross(axis, x)
        J[:, :, i + 3] = axis
    for i, parent in enumerate((5, 4, 3)):
        axis = x[parent - 1] - x[parent]
        axis /= np.linalg.norm(axis)
        J[:parent, :, 6 + i] = np.cross(axis, x[:parent] - x[parent])
    return J.reshape(24, 9)


def setup(*xyz, cls=bm.BT.TADBatchTree):
    ff, tree, _ = chain()
    system = cls([tree] * len(xyz), ff.top.atoms.mass, device="cpu")
    stage = md.SCH.build_schedule(parameters())[-1]
    streams = [md.VelocityStream(13) for _ in xyz]
    state = md.stage_state(system, torch.from_numpy(np.stack(xyz)), ff.top.bonds,
                           streams, stage.t_init, stage.cycles, new_topology=True)
    return system, state, stage.cycles[0]


def inputs(system, state):
    R, t, a, u = system.frames(*state.y)
    x = system.coords(R, t)
    return x, system.motion_subspace(a, u), rates(system, state), system.inertias(x)


def advance(system, state, cycle):
    """Observe one eager RKN4 step without replacing any solve results."""
    initial = system.x0
    movement, pivots = [], []
    factor = torch.linalg.cholesky_ex

    def observed(M):
        L, info = factor(M)
        pivots.append(int(info[0]))
        return L, info

    def zero(x):
        movement.append(float((x - initial).norm(dim=-1).max()))
        return torch.zeros_like(x), None

    try:
        with patch.object(torch.linalg, "cholesky_ex", observed):
            tad.rkn4_step(system, state, cycle.timestep, zero,
                          gamma=md.SAPROTOCOL_FBETA, T0=cycle.bath)
    except FloatingPointError as error:
        return pivots, max(movement), str(error)
    return pivots, max(movement), "ok"


def probe():
    print("PyTorch", torch.__version__, "NumPy", np.__version__, "CPU FP64")
    for cls in (bm.BT.TADBatchTree, bm.BT.TADBatchFast, bm.BT.TADBatch):
        for bend in (0., 1.e-6, .25):
            for offset in (0., 1., 10., 50.):
                x = points(offset, bend)
                J = jacobian(x)
                system, state, cycle = setup(x, cls=cls)
                _, S, _, I = inputs(system, state)
                M = system.mass_matrix(I, S)
                L, info = torch.linalg.cholesky_ex(M)
                extra = ""
                if not bend:
                    diff = float((M[0, :, 6] - M[0, :, 7]).abs().max())
                    extra = f"column delta {diff:.6g}"
                    if not int(info[0]):
                        extra += f" L[7,7] {float(L[0, 7, 7]):.6g}"
                print(cls.__name__, "bend", bend, "shift", offset,
                      "rank", np.linalg.matrix_rank(J), "initial info", int(info[0]), extra)
                if bend == 0 and cls == bm.BT.TADBatchTree:
                    for step in (1, 2):
                        pivots, displacement, outcome = advance(system, state, cycle)
                        print(" step", step, "info", pivots, "peak", displacement, outcome)
                        if outcome != "ok":
                            break


class SolverChecks(unittest.TestCase):
    def test_geometry_and_mass_independent_of_factorization_status(self):
        # Translation changes the world-origin representation. It cannot
        # make duplicate velocity columns independent.
        for offset in (0., 1., 10., 50.):
            for bend in (0., .25):
                x = points(offset, bend)
                J = jacobian(x)
                self.assertEqual(np.linalg.matrix_rank(J), 9 if bend else 8)
                if not bend:
                    np.testing.assert_array_equal(J[:, 6], J[:, 7])
                system, state, _ = setup(x)
                _, S, vel, I = inputs(system, state)
                self.assertTrue(torch.isfinite(vel).all())
                M = system.mass_matrix(I, S)[0]
                valid = system.valid[0]
                # All masses in this fixture are 100. Exclude padded slots.
                np.testing.assert_allclose(M[valid][:, valid].numpy(), 100 * (J.T @ J),
                                           atol=2.e-9, rtol=1.e-12)
                if bend:
                    self.assertEqual(int(torch.linalg.cholesky_ex(M).info), 0)

    def test_nearly_coincident_axes_still_move_independently(self):
        # Opposite unit twists cancel exactly for the straight fixture.
        # Reversing the second twist cannot cancel a small bend completely.
        rates_delta = np.zeros(9)
        rates_delta[6:8] = (1., -1.)
        for shift in (0., 1., 10., 50.):
            exact = jacobian(points(shift))
            near = jacobian(points(shift, 1.e-6))
            self.assertEqual(np.linalg.norm(exact @ rates_delta), 0.)
            self.assertGreater(np.linalg.norm(near @ rates_delta), 0.)
            self.assertEqual(np.linalg.matrix_rank(near), 9)

    def test_regular_control_survives_two_steps(self):
        for cls in (bm.BT.TADBatchTree, bm.BT.TADBatchFast, bm.BT.TADBatch):
            for offset in (0., 1., 10., 50.):
                system, state, cycle = setup(points(offset, .25), cls=cls)
                for _ in range(2):
                    info, peak, outcome = advance(system, state, cycle)
                    self.assertEqual((info, outcome), ([0, 0, 0], "ok"))
                    self.assertLess(peak, .5)

    def test_singular_leaf_is_rejected_in_mixed_batch(self):
        leaf = points(bend=.25)
        leaf[0] = [-3., 0., 0.]  # all three terminal points on the last axis
        self.assertFalse(jacobian(leaf)[:, -1].any())
        system, state, _ = setup(points(bend=.25), leaf)
        x, S, vel, I = inputs(system, state)
        M = system.mass_matrix(I, S)
        self.assertEqual(torch.linalg.cholesky_ex(M).info.tolist(), [0, 9])
        with self.assertRaisesRegex(FloatingPointError, r"solve failed in models \[1\]"):
            system.accelerations(x, S, vel, I, torch.zeros_like(x))
        self.assertEqual(system.solve_failed.tolist(), [False, True])

    def test_full_rank_force_and_temperature_failures_share_the_message(self):
        for problem in ("nonfinite force", "zero temperature"):
            system, state, cycle = setup(points(bend=.25), points(bend=.25))
            x, S, vel, I = inputs(system, state)
            self.assertEqual(torch.linalg.cholesky_ex(system.mass_matrix(I, S)).info.tolist(),
                             [0, 0])
            force = torch.zeros_like(x)
            if problem == "nonfinite force":
                force[1, 0, 0] = float("nan")
            else:
                vel[1].zero_()
                acc, ke = system.accelerations(x, S, vel, I, force)
                self.assertEqual(float(ke[1]), 0.)
                self.assertTrue(torch.isfinite(acc).all())
            with self.assertRaisesRegex(FloatingPointError, r"solve failed in models \[1\]"):
                system.accelerations(x, S, vel, I, force, md.SAPROTOCOL_FBETA, cycle.bath)
            self.assertEqual(system.solve_failed.tolist(), [False, True])


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1:] == ["--probe"]:
        probe()
    else:
        unittest.main()
