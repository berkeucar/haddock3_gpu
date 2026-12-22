"""AI-written CPU-only stage tests with synthetic points and zero forces."""
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from t_velocity_stage_offline import GPU, chain, md, parameters, tad, tad_topology, terms

# These tests need no minimizer, HADDOCK workflow, model files or CUDA.
ZX = "haddock.modules.sampling.rigidbody.gpu.zxcgr_batch"
with patch.dict(sys.modules, {ZX: SimpleNamespace(BatchZXCGR=None)}), \
        patch.object(sys, "path", [str(GPU.parent), *sys.path]):
    from gpu import batch_md as bm


def rigid_pair():
    return tad_topology.Tree(np.repeat([0, 1], 4), np.array([-1, -1]),
                             np.full(2, -1), np.full(2, -1), np.array([1, 0]), [1, 0])


def rates(system, state):
    return system.u_from_ydot(*state.y[:2], *state.yd)


def batch(ff, p, x, seeds):
    pot = SimpleNamespace(
        set_tad_subset=lambda group: None,
        nb_prm=lambda k: None,
        build_pairs=lambda x, *args, **kwargs: dict(n=0, X0=x.clone()),
        to_static=lambda pairs, old: (pairs, False),
        energy_forces=lambda x, *args, **kwargs: (x.new_zeros(len(x)), torch.zeros_like(x)),
    )
    pot.cooling_energy = lambda x, sc: pot.energy_forces(x, pot.build_pairs(
        x, "em", free=torch.ones_like(x[..., 0], dtype=torch.bool)), sc)[0]
    with patch.object(bm.BP, "BatchPotential", return_value=pot):
        return bm.BatchFlexref(ff, terms(p), p, x, seeds, [], device="cpu", graphs=False,
                               log=lambda message: None)


class BatchStage(unittest.TestCase):
    def test_mixed_forest_padding_and_order(self):
        ff, tree, x = chain()
        masses, bonds = ff.top.atoms.mass, ff.top.bonds
        st = md.SCH.build_schedule(parameters())[1]
        models = [(tree, x, 12345), (rigid_pair(), x + 1., 13), (tree, x, 92)]
        expected = []
        for tr, coords, seed in models:
            sysm = tad.TADSystem(tr, masses)
            state = md.stage_state(sysm, torch.from_numpy(coords[None]), bonds,
                                   [md.VelocityStream(seed)], st.t_init, st.cycles,
                                   new_topology=True)
            expected.append(rates(sysm, state)[0])
        self.assertFalse(torch.equal(expected[0], expected[2]))
        for cls in (bm.BT.TADBatch, bm.BT.TADBatchFast, bm.BT.TADBatchTree):
            for order in ([0, 1, 2], [2, 0, 1], [1, 2], [0]):
                trees, coords, seeds = zip(*(models[k] for k in order))
                sysb = cls(trees, masses)
                streams = [md.VelocityStream(s) for s in seeds]
                state = md.stage_state(sysb, torch.from_numpy(np.stack(coords)), bonds,
                                       streams, st.t_init, st.cycles, new_topology=True)
                q = rates(sysb, state)
                self.assertEqual(torch.count_nonzero(q[~sysb.valid]).item(), 0)
                for b, k in enumerate(order):
                    torch.testing.assert_close(q[b, sysb.valid[b]], expected[k], rtol=0., atol=1e-12)

    def test_drivers_match_through_all_cycles_and_reordering(self):
        ff, tree, x = chain()
        p = parameters()
        seeds = [12345, 77]
        coords = np.stack([x, x * 2])
        single = SimpleNamespace(pairs_for=lambda x: ([], []), energy=lambda x, *args: x * 0.)
        expected = []
        with patch.object(md.EM, "MDPotential", return_value=single), \
                patch.object(md, "build_tree", return_value=(tree, None)):
            for i, s in enumerate(seeds):
                expected.append(md.run_protocol(ff, terms(p), p, coords[i], s)["X"])
        with patch.dict(os.environ, {"H3GPU_TAD": "tree"}), \
                patch.object(bm.BT, "maxwell_u_batch", side_effect=AssertionError), \
                patch.object(md, "build_tree", return_value=(tree, None)) as build:
            for order in ([1, 0], [0], [1]):
                build.reset_mock()
                bf = batch(ff, p, coords[order], [seeds[i] for i in order])
                end, out = bf.run()
                self.assertEqual([c.args[-1] for c in build.call_args_list],
                                 [k for k in ("fle", "side", "back") for _ in order])
                self.assertEqual([len(v) for v in out["records"].values()], [1, 10, 10, 20])
                self.assertEqual(out["stats"]["force_evals"], 41 * 3)  # k2 and k3 share positions
                torch.testing.assert_close(end, torch.stack(expected)[order], rtol=0., atol=1e-11)

    def test_disabled_stages_and_zero_step_cycles(self):
        ff, tree, x = chain()
        with patch.object(md, "build_tree", return_value=(tree, None)) as build:
            for count in (0, 1, 10):
                p = parameters(mdsteps_rigid=0, mdsteps_cool1=count, mdsteps_cool2=0,
                               mdsteps_cool3=0)
                bf = batch(ff, p, x[None], [12345])
                initial = bf.streams[0].state
                end, out = bf.run()
                if count == 0:
                    self.assertEqual(bf.streams[0].state, initial)
                    self.assertEqual(out["records"], {})
                    self.assertEqual(bm.final_em_scales(bf.sched, p), bm.initial_em_scales(p))
                    build.assert_not_called()
                else:
                    self.assertEqual(build.call_args.args[-1], "fle")
                    self.assertEqual(len(out["records"]["cool1"]), 10 if count == 10 else 0)
                    stream = md.VelocityStream.for_model(12345, p, 5)
                    stream.cartesian(tree, bf.masses, 1500, new_topology=True)
                    self.assertEqual(bf.streams[0].state, stream.state)
                if count < 10:
                    torch.testing.assert_close(end, torch.from_numpy(x[None]))

    def test_capture_and_replays_do_not_redraw(self):
        # Exercise the graph branch on CPU with an eager stand-in. This
        # cannot establish CUDA capture safety or device arithmetic.
        ff, tree, x = chain()
        p = parameters(mdsteps_rigid=0, mdsteps_cool1=30, mdsteps_cool2=0, mdsteps_cool3=0)
        bf = batch(ff, p, x[None], [12345])
        bf.graphs = True
        stream = bf.streams[0]

        def capture(system, state, h, force, gamma, bath):
            def replay():
                return tad.rkn4_step(system, state, h, force, gamma=gamma, T0=bath)
            return SimpleNamespace(step=replay)

        with patch.object(md, "build_tree", return_value=(tree, None)), \
                patch.object(bm, "GraphStepper", side_effect=capture), \
                patch.object(stream, "cartesian", wraps=stream.cartesian) as draw:
            end, out = bf.run()
            draw.assert_called_once()
        self.assertEqual(out["stats"]["graph_captures"], 10)
        self.assertEqual(out["timing"]["cool1"]["steps"], 30)
        self.assertTrue(torch.isfinite(end).all())

    def test_bad_seed_count_or_incomplete_plan_stops_the_batch(self):
        ff, tree, x = chain()
        with self.assertRaises(ValueError):
            batch(ff, parameters(), x[None], [1, 2])
        bf = batch(ff, parameters(), x[None], [1])
        ff.top.bonds = []
        with patch.object(md, "build_tree", return_value=(tree, None)), \
                self.assertRaisesRegex(ValueError, "missing joint"):
            bf.run()
        self.assertEqual(bf.stats["force_evals"], 0)
