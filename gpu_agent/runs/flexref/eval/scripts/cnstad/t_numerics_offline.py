"""AI-written numerical regressions. CPU only, synthetic coordinates and restraints."""
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from t_partition_drivers_offline import LOCAL, parity
from t_velocity_batch_offline import GPU, batch, bm, chain, md, parameters, rigid_pair, tad


class Minimization(unittest.TestCase):
    def minimize(self, masks):
        ff, _, x = chain()
        ff.top.atoms.name = ["C"] * len(x)
        ff.top.atoms.resname = ["Z"] * len(x)
        p = parameters(mdsteps_rigid=0, mdsteps_cool1=0, mdsteps_cool2=0, mdsteps_cool3=0)
        driver = batch(ff, p, np.zeros((len(masks), len(x), 3)), [13] * len(masks))
        driver._store5 = lambda *args: [np.isin(np.arange(len(x)), m) for m in masks]
        driver.pot.needs_rebuild = lambda *args: False
        trials = []
        goal = torch.zeros_like(driver.X)
        for i, mask in enumerate(masks):
            goal[i, mask[0], 0] = 1.

        def quadratic(X, pairs, scales):
            trials.append(X.clone())
            force = goal - X
            return 0.5 * force.square().sum((1, 2)), force

        driver.pot.energy_forces = quadratic
        solver = GPU.parents[2] / "sampling/rigidbody/gpu/zxcgr_batch.py"
        with patch.object(bm, "BatchZXCGR", runpy.run_path(str(solver))["BatchZXCGR"]):
            final, report = driver.run(nem=10)
        torch.testing.assert_close(final, goal)
        np.testing.assert_array_equal(report["em_final"]["Efinal"], 0.)
        np.testing.assert_array_equal(report["em_final"]["ier"], 0)
        return torch.stack(trials)

    def test_mixed_freedom_trials_and_returns_match_standalone(self):
        masks = [[0], [0, 1], [3], [0, 3, 6, 7]]
        standalone = [self.minimize([m])[:, 0] for m in masks]
        for order in ([0, 0], [0, 1], [1, 0], [0, 2, 3, 1], [3, 1], [0, 2]):
            got = self.minimize([masks[i] for i in order])
            torch.testing.assert_close(got, torch.stack([standalone[i] for i in order], 1))


class Inputs(unittest.TestCase):
    def test_parity_reference_requires_unique_remarks_and_matching_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pdb"
            start = "REMARK initial structure 1 - in_1.pdb\n"
            score = "REMARK HADDOCK score: 10\n"
            path.write_text(start + score)
            self.assertEqual(parity.read_remarks(path, expected="in_1.pdb")["score"], 10.)
            for text in (score, start.replace("in_1", "in_2") + score, start * 2 + score,
                         start + score * 2, start + score + score.replace("10", "11")):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    parity.read_remarks(path, expected="in_1.pdb")

    def test_unmatched_assignment_is_not_an_empty_class(self):
        ff, _, _ = chain()
        ff.top.atoms.name = ["X"] * 8
        good = "assign (name X) (name X) 1 0 0\n"
        for left, right in (("NONE", "X"), ("X", "NONE"), ("NONE", "NONE")):
            table = good + f"assign (name {left}) (name {right}) 1 0 0"
            with patch.dict(sys.modules, LOCAL), patch.object(Path, "read_text", return_value=table), \
                    self.assertRaisesRegex(ValueError, "unmatched endpoint.*2"):
                parity._read_ambiguous("dummy.tbl", ff.top.atoms)

    def test_seed_domain(self):
        for v in (-(2**31), -1, 0, 2**31 - 1):
            self.assertEqual(md.VelocityStream(v).state, v)
        for v in (-(2**31) - 1, 2**31):
            with self.assertRaisesRegex(ValueError, "signed 32-bit"):
                md.VelocityStream(v)

    def test_two_rigid_bases_without_joints_integrate(self):
        ff, _, x = chain()
        st = md.SCH.build_schedule(parameters())[0]
        states = []
        for system in (tad.TADSystem(rigid_pair(), ff.top.atoms.mass),
                       bm.BT.TADBatchTree([rigid_pair()], ff.top.atoms.mass)):
            state = md.stage_state(system, torch.from_numpy(x[None]), ff.top.bonds,
                                   [md.VelocityStream(13)], st.t_init, st.cycles, new_topology=True)
            tad.rkn4_step(system, state, 1e-7, lambda X: (torch.zeros_like(X), X.new_zeros(len(X))))
            R, t, _, _ = system.frames(*state.y)
            states.append(system.coords(R, t))
        torch.testing.assert_close(*states, atol=1e-12, rtol=0.)
