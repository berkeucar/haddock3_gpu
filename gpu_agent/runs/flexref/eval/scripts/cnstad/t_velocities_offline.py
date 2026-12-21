"""Synthetic tests of velocity measurement and alerting. No private data or CNS."""
from pathlib import Path
import runpy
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


if __name__ == "__main__":
    unittest.main()
