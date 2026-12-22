"""Synthetic CPU checks of the reconstructed velocity map, without CNS or run data.

AI-written diagnostics for human review. These check geometry and arithmetic.
Agreement here cannot establish the CNS binary's projection or choice of root.
Run with python3 -IB and one CPU thread. No HADDOCK workflow is initialized.
"""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch


GPU = Path(__file__).resolve().parents[6] / "src/haddock/modules/refinement/flexref/gpu"


def load(name):
    spec = importlib.util.spec_from_file_location(name, GPU / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tad = load("tad")
Tree = load("tad_topology").Tree
BRANCH_BONDS = [(0, 3), (1, 6), (5, 9)]


def branch():
    # Two children of the base and one grandchild. The axes point along
    # +z, +x and +y. Each rigid group contains three non-collinear points.
    offsets = np.array([[0, 0, 0], [0, 0, 1], [2, 0, 0], [0, 2, 1]], float)
    triangle = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    x = (offsets[:, None, :] + triangle).reshape(-1, 3)
    tree = Tree(np.repeat(np.arange(4), 3), np.array([-1, 0, 0, 1]),
                np.array([-1, 0, 1, 5]), np.array([-1, 3, 6, 9]),
                np.arange(4), [0])
    return tree, x


def project(tree, x, v, bonds, *, plan=None):
    system = tad.TADSystem(tree, np.full(len(x), 100.0), device="cpu")
    positions = system.setup(torch.from_numpy(x[None]))
    _, _, point, axis = system.frames(*positions)
    if plan is None:
        plan = tad.reassign_plan(tree, bonds)
    rates = tad.cns_reassign(system, plan, x, v, point[0].numpy(), axis[0].numpy())
    return system, positions, torch.from_numpy(rates[None])


def cartesian(system, positions, rates):
    rotation, translation, point, axis = system.frames(*positions)
    coords = system.coords(rotation, translation)
    bodies = system.body_velocities(system.motion_subspace(point, axis), rates)
    return system.atom_velocities(bodies, coords)


class Reassignment(unittest.TestCase):
    def close(self, actual, expected):
        # Roundoff allowance for these small, well-scaled float64 examples.
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12, equal_nan=False)

    def test_branched_motion_and_world_origin(self):
        tree, x = branch()
        omega = np.array([0.4, -0.2, 1.1])
        translation = np.array([2.0, -0.5, 0.3])
        v = translation + np.cross(omega, x)
        # Specify the actual atom velocities without using the TAD Jacobian.
        for groups, pivot, spin in (([1, 3], 0, [0, 0, 1.5]),
                                    ([2], 1, [-0.75, 0, 0]),
                                    ([3], 5, [0, 0.25, 0])):
            moving = np.isin(tree.group, groups)
            v[moving] += np.cross(spin, x[moving] - x[pivot])
        for shift in (np.zeros(3), np.array([4., -3., 7.])):
            with self.subTest(shift=shift):
                system, positions, rates = project(tree, x + shift, v, BRANCH_BONDS)
                expected = np.r_[omega, translation - np.cross(omega, shift), 1.5, -0.75, 0.25]
                self.close(rates[0], expected)
                self.close(cartesian(system, positions, rates)[0], v)
                quat, com, _ = positions
                deriv = system.ydot_from_u(quat, com, rates)
                self.close(system.u_from_ydot(quat, com, *deriv), rates)

    def test_independent_components_in_base_order(self):
        _, x = branch()
        tree = Tree(np.repeat([0, 1], 3), np.array([-1, -1]),
                    np.array([-1, -1]), np.array([-1, -1]), np.array([1, 0]), [1, 0])
        x = x[:6]
        v = np.zeros_like(x)
        v[:3] = [1, 2, 3]
        v[3:] = np.cross([0, 1, 0], x[3:])
        system, positions, rates = project(tree, x, v, [])
        self.close(rates[0], [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3])
        self.close(cartesian(system, positions, rates)[0], v)

    def test_same_joint_different_base_changes_projected_translation(self):
        # A pure translation on just one side of a hinge cannot be represented
        # as relative rotation. The fitted base supplies the common translation.
        _, x = branch()
        x = x[:6]
        v = np.zeros_like(x)
        v[3:, 0] = 1
        for base in (0, 1):
            with self.subTest(base=base):
                order = np.array([base, 1 - base])
                tree = Tree(np.repeat([0, 1], 3), np.array([-1, base])[order],
                            np.array([-1, base * 3])[order],
                            np.array([-1, (1 - base) * 3])[order], order, [base])
                system, positions, rates = project(tree, x, v, [(0, 3)])
                self.close(rates[0], [0, 0, 0, base, 0, 0, 0])
                expected = np.tile([base, 0, 0], (6, 1))
                self.close(cartesian(system, positions, rates)[0], expected)

    def test_single_atom_reference_and_child_weights(self):
        # The last eligible record wins regardless of endpoint orientation.
        tree = Tree(np.array([0, 0, 0, 1, 2, 2, 3, 3]), np.array([-1, 0, 1, 1]),
                    np.array([-1, 0, 3, 3]), np.array([-1, 3, 4, 6]),
                    np.arange(4), [0])
        for bonds, selected in (([(4, 3), (3, 6)], 6), ([(6, 3), (4, 3)], 4),
                                ([(3, 4), (3, 6)], 6)):
            with self.subTest(bonds=bonds):
                points, weights = tad.reassign_plan(tree, [(0, 3), *bonds])
                self.close(points[1], [3, selected])
                self.close(weights[1], [1, 0.5])
                self.close(weights[2], [0.5 if selected == 4 else 1, 1])
                self.close(weights[3], [0.5 if selected == 6 else 1, 1])

    def test_weighted_fit_and_rank_deficient_fit(self):
        x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        v = np.zeros_like(x)
        v[0, 1] = 1
        # Weighted centroid (0.4, 0.4), Lz = -0.2 and Izz = 1.2.
        self.close(tad._omega_fit(x, v, np.array([0.5, 1., 1.])), [0, 0, -1 / 6])
        # Rotation along a two-point group's own axis is unobservable.
        self.close(tad._omega_fit(x[:2], v[:2], np.ones(2)), [0, 0, -1])
        self.close(tad._omega_fit(x[:1], v[:1], np.ones(1)), [0, 0, 0])

    def test_linearity_for_arbitrary_cartesian_inputs(self):
        tree, x = branch()
        a, b = np.random.default_rng(37).normal(size=(2, *x.shape))
        qa, qb = (project(tree, x, v, BRANCH_BONDS)[2] for v in (a, b))
        self.close(project(tree, x, 2 * a - b, BRANCH_BONDS)[2], 2 * qa - qb)
        self.close(project(tree, x, np.zeros_like(x), BRANCH_BONDS)[2], torch.zeros_like(qa))

    def test_first_force_free_step_preserves_translation(self):
        tree, x = branch()
        v = np.tile([1., 2., -3.], (len(x), 1))
        system, positions, rates = project(tree, x, v, BRANCH_BONDS)
        state = tad.TADState(*positions, *system.ydot_from_u(*positions[:2], rates))

        def zero_force(coords):
            return torch.zeros_like(coords), coords.new_zeros(1)

        dt = 0.001
        tad.rkn4_step(system, state, dt, zero_force, gamma=0.0)
        rotation, translation, _, _ = system.frames(*state.y)
        self.close(system.coords(rotation, translation)[0], x + dt * v)
        self.close(system.u_from_ydot(*state.y[:2], *state.yd), rates)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
