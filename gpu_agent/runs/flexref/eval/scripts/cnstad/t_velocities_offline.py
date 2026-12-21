"""Synthetic tests of velocity measurement and alerting. No private data or CNS."""
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


probe = runpy.run_path(str(Path(__file__).with_name("probe_velocities.py")))
GROUP = np.repeat([1, 2, 3], [3, 1, 3])
BONDS = [(i, i+1) for i in range(1, len(GROUP))]


class VelocityChecks(unittest.TestCase):
    def test_precision_and_row_identity(self):
        x = np.random.default_rng(43).normal(size=(len(GROUP), 3)) * 23
        x[0] = [0., -1e-9, 23.456789012345]
        parts = []
        scaled = x * probe["SCALE"]
        for _ in range(probe["DIGITS"]):
            digit = np.rint(scaled)
            parts.append(probe["points"](GROUP, digit / 1000))
            scaled = (scaled - digit) * probe["RADIX"]
        with patch.object(Path, "read_text", side_effect=parts):
            y = probe["read_dump"](".", "v1", GROUP)
        np.testing.assert_allclose(x, y, rtol=0., atol=3e-20)
        for bad in (parts[0].replace("ATOM      1", "ATOM      2"),
                    parts[0].replace("ATOM      1", "missing"),
                    parts[0].replace("   0.000", "     NaN", 1)):
            with patch.object(Path, "read_text", side_effect=[bad]), self.assertRaises(ValueError):
                probe["read_dump"](".", "v1", GROUP)

    def test_step_and_energy_must_be_complete(self):
        text = ("TORMD3: number of degrees of freedom= 8\nInitial Conditions\n"
                "Etotal =0.000 grad(E)=0.000\nstep= 1 at 0.00000 ps\n"
                "Etotal =0.000 grad(E)=0.000\n")
        probe["check_step"](text, 8)
        for bad in (text * 2, text.replace("= 8", "= 9"), text.replace("1 at", "2 at"),
                    text.replace("grad(E)=0", "grad(E)=1"), text.split("step=")[0]):
            with self.assertRaises(ValueError):
                probe["check_step"](bad, 8)

    def test_stage_inputs_and_observations(self):
        for stage, bath in enumerate((2000, 2000, 1000, 1000)):
            script = probe["commands"](GROUP, BONDS, stage, 0.)
            self.assertEqual(script.count("reassign true"), 1)
            self.assertIn("flag exclude * end", script)
            self.assertIn("ntrfrq=0\n tcoupling=false", script)
            self.assertIn(f"set seed={7243+stage} end", script)
            self.assertEqual([s for s in script.splitlines() if "maxwell" in s],
                             [f"do (v{c}=maxwell({bath})) (all)" for c in "xyz"])
            before, after = script.split("timestep=0.0000000")
            self.assertIn("output=v03.pdb", before)
            self.assertIn("output=v13.pdb", after)
            self.assertEqual(probe["commands"](GROUP, BONDS, stage, 1e-7),
                             before + "timestep=0.0000001" + after)
        with self.assertRaises(ValueError):
            probe["commands"](GROUP, BONDS, 0, 1e-3)

    def test_single_component_regression_and_nonfinite(self):
        x = np.zeros((1000, 3))
        v = np.ones_like(x)
        check = probe["errors"]
        self.assertFalse(probe["alarm"](check((x, v), (x, v), 12)))
        bad = v.copy()
        bad[-1, 2] = -1
        row = check((x, v), (x, bad), 12)
        np.testing.assert_array_equal(row, [2, 0, 0, 0])
        self.assertTrue(probe["alarm"](row))
        for value in (np.nan, np.inf):
            bad[0, 0] = value
            with self.assertRaises(ValueError):
                check((x, v), (x, bad), 12)
        with self.assertRaises(ValueError):
            check((x, v), (x, v[:-1]), 12)

    def test_distinguish_local_rotation_from_inherited_motion(self):
        # A singleton on the z axis with two children on orthogonal axes.
        tree = SimpleNamespace(group=np.repeat(range(4), [3, 1, 3, 3]),
                               order=np.arange(4), parent=np.array([-1, 0, 1, 1]),
                               j_in=np.array([-1, 0, 3, 3]), j_out=np.array([-1, 3, 4, 7]))
        x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                      [1, 0, 1], [1, 1, 1], [1, 0, 2],
                      [0, 1, 1], [0, 1, 2], [-1, 1, 1]], float)
        plan = ([None, [3, 4], None, None], None)
        v0 = np.zeros_like(x)
        v0[7, 0] = -1.
        observed = np.zeros_like(x)
        observed[3:] = np.cross([0., 0., 1.], x[3:])
        changes, alternatives = probe["localize"](tree, plan, x, v0, observed, np.zeros_like(x))
        self.assertEqual(list(changes), [2])
        self.assertAlmostEqual(changes[2], 1.)
        self.assertEqual(alternatives[0][0], 2)
        self.assertAlmostEqual(alternatives[0][1], 0.)
        self.assertEqual(probe["localize"](tree, plan, x, v0, observed, observed), ({}, []))

    def test_reject_unobservable_or_inconsistent_motion(self):
        with self.assertRaises(ValueError):
            probe["projected_rotation"](np.zeros((3, 3)), np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            probe["projected_rotation"](np.eye(3), np.eye(3))


if __name__ == "__main__":
    unittest.main()
