"""AI-written CPU tests for solver failure, cooling checks and CNS schedule retention."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from t_partition_drivers_offline import energy as energy_module, parity
from t_velocity_batch_offline import batch, bm, chain, md, parameters, rigid_pair, tad
from t_velocity_stage_offline import terms


class SolveChecks(unittest.TestCase):
    def test_degenerate_isolated_base_rejected_for_either_driver(self):
        ff, _, x = chain()
        st = md.SCH.build_schedule(parameters())[0]
        for size in (2, 4):
            tr = rigid_pair()
            tr.group[:] = np.repeat([0, 1], [size, len(x) - size])
            x[:size] = np.arange(size)[:, None] + np.array([.1, .05, .8])
            for system in (tad.TADSystem(tr, ff.top.atoms.mass),
                           bm.BT.TADBatchTree([tr], ff.top.atoms.mass)):
                with self.assertRaisesRegex(ValueError, "degenerate isolated base 0 in model 0"):
                    md.stage_state(system, torch.from_numpy(x[None]), ff.top.bonds,
                                   [md.VelocityStream(13)], st.t_init, st.cycles, new_topology=True)

    def test_failed_intermediate_factor_or_solution_rejects_batch(self):
        ff, tree, x = chain()
        p = parameters(mdsteps_cool1=0, mdsteps_cool2=0, mdsteps_cool3=0)
        original = torch.linalg.cholesky_ex
        for kind in ("info", "nan"):
            calls = []

            def fail(M):
                L, status = original(M)
                calls.append(1)
                if len(calls) == 2:
                    if kind == "info":
                        status[1] = 3
                    else:
                        L[1, 0, 0] = float("nan")
                return L, status

            bf = batch(ff, p, np.stack([x, x]), [3, 13])
            with patch.object(md, "build_tree", return_value=(tree, None)), \
                    patch.object(torch.linalg, "cholesky_ex", fail), \
                    self.assertRaisesRegex(FloatingPointError, r"solve failed in models \[1\]"):
                bf.run()
            self.assertEqual(len(calls), 2)

    def test_nonfinite_last_solution_is_detected_before_velocity_is_discarded(self):
        ff, tree, x = chain()
        p = parameters(mdsteps_cool1=0, mdsteps_cool2=0, mdsteps_cool3=0)
        solve = torch.cholesky_solve
        pot = SimpleNamespace(pairs_for=lambda x: ([], []), energy=lambda x, *args: x * 0.)
        for single in (True, False):
            calls = []

            def fail(*args):
                result = solve(*args)
                calls.append(1)
                if len(calls) == 4:
                    result[0, 0] = float("nan")
                return result

            with patch.object(md, "build_tree", return_value=(tree, None)), \
                    patch.object(md.EM, "MDPotential", return_value=pot), \
                    patch.object(torch, "cholesky_solve", fail), \
                    self.assertRaisesRegex(FloatingPointError, "mass matrix"):
                if single:
                    md.run_protocol(ff, terms(), p, x, 13)
                else:
                    batch(ff, p, x[None], [13]).run()
            self.assertEqual(len(calls), 4)

    def test_simulated_replay_and_warmup_failures_cannot_fall_back(self):
        ff, tree, x = chain()
        for mode in ("replay", "warmup"):
            bf = batch(ff, parameters(mdsteps_rigid=3), x[None], [13])
            bf.graphs = True
            calls = []

            def capture(system, trial, h, force, gamma, bath):
                if mode == "warmup":
                    raise FloatingPointError("mass matrix during warmup")

                def replay():
                    calls.append(1)
                    result = tad.rkn4_step(system, trial, h, force, gamma=gamma, T0=bath)
                    if len(calls) == 2:
                        system.solve_failed[0] = True
                    return result
                return SimpleNamespace(step=replay)

            with patch.object(md, "build_tree", return_value=(tree, None)), \
                    patch.object(bm, "GraphStepper", side_effect=capture), \
                    self.assertRaisesRegex(FloatingPointError, "mass matrix"):
                bf.run()
            self.assertEqual(len(calls), 2 if mode == "replay" else 0)


class Cooling(unittest.TestCase):
    def test_chunked_endpoint_matches_real_full_potential(self):
        # Vary coordinates and per-model restraint masks across chunk boundaries.
        _, _, x = chain()
        X = torch.from_numpy(np.stack([x * (2. + i / 10.) for i in range(17)]))
        val = torch.ones(1, dtype=X.dtype)
        fft = SimpleNamespace(
            N=8, nb=SimpleNamespace(e14fac=.8, eps=1.), ron2=36., roff2=64.,
            T=1, ti=torch.zeros(8, dtype=torch.long), A=val, B=val, A14=val, B14=val,
            rmin2=val, rmin2_14=val, q=torch.arange(8) * .05,
            seg=list("AAAABBBB"), excl=[(0, 1)], ff=SimpleNamespace(pairs14=np.array([[0, 3]])),
            bonds=torch.tensor([[0, 1]]), bk=val, bb=val, angles=torch.tensor([[0, 1, 2]]),
            ak=val, at=val, diheds=torch.tensor([[0, 1, 2, 3]]), dk=val, dn=val, dd=val,
            imprs=torch.tensor([[4, 5, 6, 7]]), ik=val, inn=val, idd=val)
        air = energy_module.AIR([SimpleNamespace(sel1=np.array([0]), sel2=np.array([7]),
                                                  d=.5, dminus=.1, dplus=.1)])
        sets = [([[0, 1, 2, 3]], [i + 1.], [10.], [5.]) for i in range(len(X))]
        pot = bm.BP.BatchPotential(fft, air, sets, np.arange(len(X))[:, None] % 2, device="cpu")
        pot.use_triton = False
        sc = md._scales(md.SCH.build_schedule(parameters(sinter_rigid_init=.3))[1].cycles[0])
        full = pot.build_pairs(X, "em", free=torch.ones_like(X[..., 0], dtype=torch.bool))
        expected = pot.energy_forces(X, full, sc)[0]
        pot.set_tad_subset(torch.zeros_like(X[..., 0], dtype=torch.long))
        with patch.object(pot, "nonbonded", wraps=pot.nonbonded) as nb:
            actual = pot.cooling_energy(X, sc)
        self.assertEqual([len(call.args[0]) for call in nb.call_args_list], [8, 8, 1])
        self.assertTrue(all(not call.kwargs["forces"] for call in nb.call_args_list))
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-10)

    def test_complete_endpoint_energy_at_each_cooling_cycle(self):
        ff, tree, x = chain()
        for steps, count in ((1, 10), (10, 10)):
            p = parameters(mdsteps_cool1=steps, mdsteps_cool2=0, mdsteps_cool3=0)
            bf = batch(ff, p, x[None], [13])
            checked = []

            def build(points, mode, group=None, free=None):
                if mode == "em":
                    self.assertTrue(free.all())
                return dict(n=0, X0=points.clone(), mode=mode)

            def energy(points, pairs, sc, **kwargs):
                if kwargs.get("energy", True):
                    self.assertFalse(kwargs.get("bonded_subset", False))
                    self.assertEqual(pairs["mode"], "em")
                    torch.testing.assert_close(points, pairs["X0"])
                    checked.append(points.clone())
                return points.new_full((1,), 99_999_999.), torch.zeros_like(points)

            bf.pot.build_pairs = build
            bf.pot.energy_forces = energy
            with patch.object(md, "build_tree", return_value=(tree, None)):
                final, _ = bf.run()
            self.assertEqual(len(checked), count)
            torch.testing.assert_close(checked[-1], final, atol=0., rtol=0.)

    def test_high_and_nonfinite_energy_stops_both_paths(self):
        with self.assertRaises(FloatingPointError):
            md.check_cooling_energy(torch.tensor([100_000_000.], dtype=torch.float32))
        ff, tree, x = chain()
        p = parameters(mdsteps_rigid=0, mdsteps_cool1=10, mdsteps_cool2=0, mdsteps_cool3=0)
        for bad in (100_000_000., float("inf"), -float("inf"), float("nan")):
            bf = batch(ff, p, np.stack([x, x]), [1, 3])

            def energy(points, pairs, sc, **kwargs):
                values = [0., bad] if kwargs.get("energy", True) else [0., 0.]
                return points.new_tensor(values), torch.zeros_like(points)

            bf.pot.energy_forces = energy
            with patch.object(md, "build_tree", return_value=(tree, None)), \
                    self.assertRaisesRegex(FloatingPointError, r"cooling energy in models \[1\]"):
                bf.run()
            self.assertEqual(bf.stats["force_evals"], 3)

            def single(points, *args):
                return points.sum((1, 2)) * 0. + (0. if points.requires_grad else bad)

            pot = SimpleNamespace(energy=single, pairs_for=lambda x: ([], []))
            with patch.object(md.EM, "MDPotential", return_value=pot), \
                    patch.object(md, "build_tree", return_value=(tree, None)), \
                    self.assertRaisesRegex(FloatingPointError, r"cooling energy in models \[0\]"):
                md.run_protocol(ff, terms(), p, x, 13)

    def test_schedule_and_parity_retention_for_every_stage_combination(self):
        keys = ("mdsteps_rigid", "mdsteps_cool1", "mdsteps_cool2", "mdsteps_cool3")
        for bits in range(16):
            p = parameters(sinter_rigid_init=.1, sinter_rigid_final=.2,
                           sinter_cool2_final=.3, sinter_cool3_final=.4,
                           **{k: 20 if bits & (1 << i) else 0 for i, k in enumerate(keys)})
            sched = md.SCH.build_schedule(p)
            last = bits.bit_length()
            scale = bm.final_em_scales(sched, p)
            self.assertAlmostEqual(scale.kinter, (1., .1, .2, .3, .4)[last])
            rsw = (1., 1., 1., 2., 3.)[last]
            asym = (2., 1., 2., 3., 4.)[last]
            masy = asym if last else -.1
            self.assertEqual((scale.air_rsw, scale.air_mrsw), (rsw, rsw))
            np.testing.assert_allclose(parity._scoring_air(p), [4., rsw, asym, rsw, masy])
            injected = parity._reference_noe(p)
            if last:
                for cls in ("ambi", "dist", "hbon"):
                    for keyword, v in (("rswitch", rsw), ("mrswitch", rsw),
                                       ("asym", asym), ("masym", masy)):
                        self.assertIn(f"    {keyword} {cls} {v}\n", injected)
            else:
                self.assertEqual(injected, "")

    def test_zero_scale_mutates_only_in_enabled_cooling_script(self):
        for val in (0., 1e-9):
            p = parameters(ambig_hot=val, unambig_hot=val, hbond_hot=val, ambig_cool3=val)
            hot, cool, _, _ = md.SCH.build_schedule(p)
            c = hot.cycles[0]
            self.assertEqual((c.ambig, c.unambig, c.hbond), (val,) * 3)
            self.assertGreater(cool.cycles[0].ambig, 0.)
            self.assertEqual(parity._scoring_air(p)[0], val or 1e-6)
            self.assertEqual("evaluate ($Data.ambig_cool3" in parity._reference_noe(p), val == 0.)
            p["mdsteps_cool3"] = 0
            self.assertEqual(parity._scoring_air(p)[0], val)
            self.assertNotIn("evaluate ($Data.ambig_cool3", parity._reference_noe(p))
