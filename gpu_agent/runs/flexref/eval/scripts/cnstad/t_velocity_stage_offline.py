"""AI-written synthetic CPU checks of CNS stage entry, pending human review."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from t_reassignment_offline import GPU, cartesian
from t_tree_bases_offline import audit

with patch.object(sys, "path", [str(GPU.parent), *sys.path]):
    from gpu import md, schedule, tad, tad_topology
    from gpu.velocity import RestraintPartition


class Atoms(SimpleNamespace):
    def __len__(self):
        return len(self.name)


def chain():
    """Synthetic CNS fixture, eight points initialized by three random passes."""
    top = audit["FixedGroups"](8, [(i, i+1) for i in range(1, 8)])
    top.atoms = Atoms(**vars(top.atoms))
    top.atoms.mass = np.full(8, 100.)
    top.atoms.resid = ["1"] * 8
    top.atoms.segid = ["X"] * 8
    ff = SimpleNamespace(top=top, dihe_k=(), impr_k=())
    labels = np.repeat(np.arange(4), [3, 1, 1, 3])
    tree = tad_topology.build_tree(ff, labels)
    x = md.VelocityStream(7243)._uniforms(24).reshape(3, 8).T.copy()
    return ff, tree, x


def parameters(**overrides):
    p = dict(timestep=1e-7, nemsteps=0, temp_high=2000, mdsteps_rigid=1,
             sinter_rigid_init=1, sinter_rigid_final=1, sinter_cool2_init=1,
             sinter_cool2_final=1, sinter_cool3_init=1, sinter_cool3_final=1)
    for i, name in enumerate(("hot", "cool1", "cool2", "cool3")):
        for key in ("unambig", "ambig", "hbond", "asy", "masy", "rswi", "mrswi", "dihedrals"):
            p[f"{key}_{name}"] = i + 1.
        if i:
            p[f"mdsteps_{name}"] = 20 if i == 3 else 10
            p[f"temp_{name}_init"] = 2000 - 500 * i
            p[f"temp_{name}_final"] = p[f"temp_{name}_init"] - 100
    p.update(overrides)
    return p


def terms(params=None):
    return SimpleNamespace(fft=SimpleNamespace(nb=SimpleNamespace(roff=8.5)), air=None,
                           partition=RestraintPartition(params or {}, 5))


class SingleStage(unittest.TestCase):
    def test_force_free_step_against_pinned_cns(self):
        # No partition. Initial velocities at 2000 K. CNS printed these
        # atom velocities after a single force-free, uncoupled step.
        expected = [
            [-8.83090620453490, 0.57862997394814, 3.77723566303905],
            [4.33015178441253, 2.15340474294614, -12.52457841404777],
            [-4.52939051501597, -6.89468964104452, -10.43761703175857],
            [-8.89432181456389, 1.08068575160498, 4.42277347554358],
            [3.52137862293095, 1.05882574562164, -10.02527077303692],
            [-4.33210024787182, -7.79436609453964, -6.87515221835412],
            [-1.34816258018992, 3.65663571298738, -2.91423978776121],
            [-2.82141577301980, 1.46465518892415, -2.66207866574252],
        ]
        ff, tree, x = chain()
        system = tad.TADSystem(tree, ff.top.atoms.mass)
        stage = schedule.build_schedule(parameters(tadfactor=1))[0]
        pot = SimpleNamespace(pairs_for=lambda x: ([], []), energy=lambda x, *args: x * 0.)
        actual_step = tad.rkn4_step
        observed = []

        def step(system, state, *args, **kwargs):
            info = actual_step(system, state, *args, **kwargs)
            u = system.u_from_ydot(*state.y[:2], *state.yd)
            observed.append(cartesian(system, state.y, u)[0].numpy())
            return info

        with patch.object(tad, "rkn4_step", step), patch.object(tad, "maxwell_u", side_effect=AssertionError):
            md.run_stage(system, pot, [], torch.from_numpy(x[None]), stage.t_init,
                         stage.cycles, 0., stream=md.VelocityStream(12345), bonds=ff.top.bonds)
        self.assertEqual(len(observed), 1)
        np.testing.assert_allclose(observed[0], expected, rtol=0., atol=1e-11)

    def test_four_stage_replay_against_pinned_cns(self):
        # Five synthetic NOEs, topology reuse then two resets. Compare
        # vx(1), vy(4), vz(8) at the end of each uncoupled stage.
        expected = [
            [-5.47808550219800, 7.99580650187043, -2.82527009609419],
            [-5.90542126972360, -0.61630141857623, 4.84925086754259],
            [-2.03029674904779, 3.94274208531388, -0.34827163790584],
            [0.09904455261237, -1.38593714155877, 0.56622573970932],
        ]
        ff, tree, x = chain()
        pot = SimpleNamespace(pairs_for=lambda x: ([], []), energy=lambda x, *args: x * 0.)
        actual_step = tad.rkn4_step
        observed = []

        def step(system, state, *args, **kwargs):
            info = actual_step(system, state, *args, **kwargs)
            u = system.u_from_ydot(*state.y[:2], *state.yd)
            v = cartesian(system, state.y, u)[0].numpy()
            observed.append(v[[0, 3, 7], [0, 1, 2]])
            return info

        with patch.object(md.EM, "MDPotential", return_value=pot), \
                patch.object(md, "build_tree", return_value=(tree, None)), \
                patch.object(tad, "rkn4_step", step):
            md.run_protocol(ff, terms(), parameters(), x, 12345, fbeta=0.)
        np.testing.assert_allclose(np.array(observed)[[0, 10, 20, 40]], expected,
                                   rtol=0., atol=1e-11)

    def test_schedule_omits_only_disabled_stages(self):
        for bits in range(16):
            counts = [int(bool(bits & (1 << i))) for i in range(4)]
            sched = schedule.build_schedule(parameters(**dict(zip(
                ("mdsteps_rigid", "mdsteps_cool1", "mdsteps_cool2", "mdsteps_cool3"), counts))))
            names = ("hightemp", "cool1", "cool2", "cool3")
            self.assertEqual([s.name for s in sched], [k for k, on in zip(names, counts) if on])
            for s in sched:
                self.assertTrue(s.cycles[0].reassign)
                self.assertFalse(any(c.reassign for c in s.cycles[1:]))
            if not sched:
                self.assertEqual(md.final_em_scales(sched, "initial"), "initial")

    def test_driver_reuses_hot_tree_and_carries_state(self):
        ff, tree, x = chain()
        steps, builds, draws = [], [], []
        draw = md.VelocityStream.cartesian

        def sample(stream, current, masses, bath, *, new_topology):
            draws.append((bath, new_topology))
            return draw(stream, current, masses, bath, new_topology=new_topology)

        def step(system, state, h, force_fn, gamma, T0):
            steps.append((state, T0))
            return None, torch.zeros(1), torch.ones(1)

        def build(*args):
            builds.append(args[-1])
            return tree, None

        pot = SimpleNamespace(pairs_for=lambda x: ([], []), energy=lambda x, *args: x.new_zeros(1))
        with patch.object(md.EM, "MDPotential", return_value=pot), patch.object(md, "build_tree", build), \
                patch.object(tad, "rkn4_step", step), patch.object(md.VelocityStream, "cartesian", sample):
            md.run_protocol(ff, terms(), parameters(), x, 12345)
            self.assertEqual(builds, ["fle", "side", "back"])
            self.assertEqual(draws, [(2000, True), (1500, False), (1000, True), (500, True)])
            self.assertEqual(len(steps), 41)
            self.assertEqual([steps[i][1] for i in (0, 1, 11, 21)], [2000, 1490, 990, 495])
            self.assertEqual(len({id(state) for state, _ in steps}), 4)
            self.assertIs(steps[1][0], steps[10][0])
            builds.clear()
            draws.clear()
            p = parameters(mdsteps_rigid=0, mdsteps_cool2=0, mdsteps_cool3=0)
            md.run_protocol(ff, terms(), p, x, 12345)
            self.assertEqual((builds, draws), (["fle"], [(1500, True)]))

    def test_invalid_stage_entry_fails_closed(self):
        ff, tree, x = chain()
        sysm = tad.TADSystem(tree, ff.top.atoms.mass)
        cycles = schedule.build_schedule(parameters())[1].cycles

        def start():
            return md.stage_state(sysm, torch.from_numpy(x[None]), ff.top.bonds,
                                  [md.VelocityStream(3)], 500., cycles, new_topology=True)

        cycles[1].reassign = True
        with self.assertRaises(ValueError):
            start()
        cycles[1].reassign = False
        cycles[0].reassign = False
        with self.assertRaises(ValueError):
            start()
        cycles[0].reassign = True
        with patch.object(md.VelocityStream, "cartesian", return_value=np.full_like(x, np.inf)):
            with self.assertRaises(FloatingPointError):
                start()
        x[3] = x[4]
        with self.assertRaises(FloatingPointError):
            start()
