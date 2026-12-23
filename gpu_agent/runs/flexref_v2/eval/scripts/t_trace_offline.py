"""Synthetic CPU regressions for the opt-in solver observer. AI-written."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from solver_trace import SolverTrace, spectrum
from t_solver_offline import chain, inputs, md, parameters, points, setup, tad
from t_velocity_batch_offline import batch, rigid_pair
from probe_solver_cns import zero_determinant


def step(system, state, cycle):
    tad.rkn4_step(system, state, cycle.timestep, lambda x: (torch.zeros_like(x), None),
                  gamma=md.SAPROTOCOL_FBETA, T0=cycle.bath)


def fixture():
    system, state, cycle = setup(points(bend=.25), points(bend=.25))
    trace = SolverTrace(system)
    trace.begin("cool3", 2, 7, "eager")
    return system, state, cycle, trace


class TraceChecks(unittest.TestCase):
    def test_reference_abort_even_if_process_exits_zero(self):
        text = ("%SWEEPOUT2 error encountered: THERE IS A ZERO DETERMINANT\n"
                "Program will stop immediately.\nProgram stopped at: 12:34:56")
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertTrue(zero_determinant(text, path))
            self.assertFalse(zero_determinant("Program stopped at:", path))
            for extra in ("\nstep= 1", "\n%other error", "\nNaN"):
                with self.assertRaisesRegex(ValueError, "ambiguous"):
                    zero_determinant(text + extra, path)
            (path / "v10.pdb").touch()
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                zero_determinant(text, path)

    def test_cooling_transition_rebuilds_and_redraws_at_current_position(self):
        ff, tree, x = chain()
        params = parameters(mdsteps_rigid=0, mdsteps_cool1=0)
        driver = batch(ff, params, x[None], [13])
        stream = driver.streams[0]
        before = driver.X.clone()
        with patch.object(md, "build_tree", side_effect=[(rigid_pair(), None),
                                                       (tree, None)]) as build, \
                patch.object(stream, "cartesian", wraps=stream.cartesian) as draw, \
                patch.object(md, "stage_state", wraps=md.stage_state) as setup_state:
            cool2, cool3 = driver.sched[-2:]
            driver.stage(cool2)
            boundary = driver.X.clone()
            self.assertFalse(torch.equal(boundary, before))
            driver.stage(cool3)
        self.assertEqual([c.args[-1] for c in build.call_args_list], ["side", "back"])
        self.assertEqual([c.kwargs["new_topology"] for c in draw.call_args_list], [True, True])
        self.assertEqual([c.args[0].njoints for c in draw.call_args_list], [0, 3])
        self.assertTrue(torch.equal(setup_state.call_args_list[1].args[1], boundary))

    def test_unmodified_step_and_cached_factor(self):
        system, state, cycle, trace = fixture()
        baseline, expected, _, _ = fixture()
        step(baseline, expected, cycle)
        with trace.observe():
            step(system, state, cycle)
        self.assertIsNone(sys.gettrace())
        self.assertEqual(trace.report(accepted=True), dict(stage="cool3", cycle=2, step=7,
                         phase="eager", accepted=True, complete=True, calls=4, first=[]))
        for a, b in zip(state.y + state.yd, expected.y + expected.yd, strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(system.solve_failed.tolist(), [False, False])
        reused = trace.records[:, 0, trace._fields.index("reused")]
        self.assertEqual(reused.tolist(), [0., 0., 1., 0.])

    def test_spectrum_excludes_padding_and_keeps_nearby_hinges(self):
        system, state, _ = setup(points(), points(bend=.001))
        _, S, _, Ig = inputs(system, state)
        M = system.mass_matrix(Ig, S)
        exact, near = [spectrum(m, valid) for m, valid in zip(M, system.valid)]
        self.assertEqual((exact["rank"], near["rank"], near["dof"]), (8, 9, 9))
        self.assertGreater(exact["condition"], near["condition"])
        M[0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            spectrum(M[0], system.valid[0])

    def test_singular_row_original_exception_and_no_state_advance(self):
        leaf = points(bend=.25)
        leaf[0] = [-3., 0., 0.]
        system, state, cycle = setup(points(bend=.25), leaf)
        trace = SolverTrace(system)
        trace.begin("cool3", 1, 1, "proposal")
        before = [v.clone() for v in state.y + state.yd]
        with self.assertRaisesRegex(FloatingPointError, r"solve failed in models \[1\]"):
            with trace.observe():
                step(system, state, cycle)
        self.assertIsNone(sys.gettrace())
        self.assertEqual(system.solve_failed.tolist(), [False, True])
        for a, b in zip(state.y + state.yd, before):
            self.assertTrue(torch.equal(a, b))
        record = trace.report(accepted=False)
        self.assertFalse(record["complete"])
        bad, = record["first"]
        self.assertEqual((bad["row"], bad["substep"], bad["info"]), (1, "k1", 9))
        self.assertIn("factorization", bad["issues"])
        self.assertIn("solver flag", bad["issues"])
        trace.begin("cool3", 1, 1, "checked")
        self.assertEqual(trace.report(accepted=False)["calls"], 0)
        self.assertEqual(system.solve_failed.tolist(), [False, True])
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            trace.report(accepted=True)

    def test_first_bad_solution_at_k3_uses_cached_factor(self):
        system, state, cycle, trace = fixture()
        solve = torch.cholesky_solve
        calls = 0

        def bad_solution(*args):
            nonlocal calls
            calls += 1
            result = solve(*args)
            if calls == 3:
                result[1, 1, 0] = float("inf")
            return result

        with patch.object(torch, "cholesky_solve", bad_solution), self.assertRaises(
                FloatingPointError), trace.observe():
            step(system, state, cycle)
        bad, = trace.report(accepted=False)["first"]
        self.assertEqual((bad["row"], bad["substep"], bad["info"]), (1, "k3", 0))
        self.assertTrue(bad["reused"])
        self.assertIn("solution", bad["issues"])
        self.assertNotIn("factorization", bad["issues"])

    def test_nonfinite_factor_before_masking(self):
        system, state, cycle, trace = fixture()
        chol = torch.linalg.cholesky_ex

        def bad_factor(M):
            L, info = chol(M)
            L[1, 2, 2] = float("nan")
            return L, info

        with patch.object(torch.linalg, "cholesky_ex", bad_factor), self.assertRaises(
                FloatingPointError), trace.observe():
            step(system, state, cycle)
        bad, = trace.report(accepted=False)["first"]
        self.assertIn("factor", bad["issues"])
        self.assertNotIn("solution", bad["issues"])
        self.assertIsNone(bad["min_diagonal"])

    def test_force_inertia_and_thermostat_are_distinguishable(self):
        for cause in ("force", "inertia", "temperature"):
            with self.subTest(cause=cause):
                system, state, cycle, trace = fixture()
                x, S, vel, Ig = inputs(system, state)
                force = torch.zeros_like(x)
                if cause == "force":
                    force[1, 0, 0] = float("nan")
                elif cause == "inertia":
                    Ig[1, 0].fill_(float("nan"))
                else:
                    vel[1].zero_()
                with self.assertRaises(FloatingPointError), trace.observe():
                    system.accelerations(x, S, vel, Ig, force, md.SAPROTOCOL_FBETA, cycle.bath)
                report = trace.report(accepted=False)
                json.dumps(report, allow_nan=False)
                bad, = report["first"]
                self.assertIn(cause, bad["issues"])
                self.assertEqual(bad["row"], 1)
                if cause == "temperature":
                    self.assertEqual((bad["kinetic"], bad["temperature"]), (0., 0.))
                    self.assertNotIn("solution", bad["issues"])
                    self.assertIn("acceleration", bad["issues"])
                if cause == "force":
                    self.assertIn("rhs", bad["issues"])
                    self.assertNotIn("factorization", bad["issues"])
                if cause == "inertia":
                    self.assertIn("matrix", bad["issues"])
                    self.assertIn("kinetic", bad["issues"])

    def test_does_not_replace_an_existing_tracer(self):
        _, _, _, trace = fixture()
        with trace.observe(), self.assertRaises(RuntimeError), trace.observe():
            self.fail("nested observer")
        self.assertIsNone(sys.gettrace())


if __name__ == "__main__":
    unittest.main()
