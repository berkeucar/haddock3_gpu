"""Synthetic checks of the base diagnostic. No CNS, private data or GPU."""
from pathlib import Path
import runpy
import unittest

import numpy as np


HERE = Path(__file__).resolve().parent
probe = runpy.run_path(str(HERE / "probe_bases.py"))
audit = runpy.run_path(str(HERE / "audit_reassignment.py"))

# Two tied three-member groups followed by an isolated four-member group.
LABELS = np.repeat([1, 2, 3], [3, 3, 4])
BONDS = [(i, i + 1) for i in range(1, 10) if i != 6]
DUMP = """DTOREST2: total number of groups 3
DTOREST2: total number of joints 1
DTOREST2: total number of closed loops 0
DTOREST2: total number of distinct bodies 2
TREE TOPOLOGY FOLLOWS:
The number of trees is 2
Tree 1 has 1 chains
The base is group 2
Chain Number 1
Link 1 is group 2 INATM = 0 OUTATM = 4
Link 2 is group 1 INATM = 3 OUTATM = 0
Tree 2 has 1 chains
The base is group 3
Chain Number 1
Link 1 is group 3 INATM = 0 OUTATM = 0
More topology information
Program stopped at: 00:00:00
"""


class Diagnostic(unittest.TestCase):
    def test_production_builder_with_predicted_bases(self):
        roots, tree = audit["predicted_tree"](LABELS, BONDS)
        bases, edges = probe["check_output"](DUMP, LABELS, BONDS, audit)
        self.assertEqual(roots, [2, 3])
        self.assertEqual(edges, [(2, 1, 4, 3)])
        check = audit["check_prediction"]
        check(roots, tree, bases, edges)
        for wrong in ([], edges * 2, [(1, 2, 3, 4)], [(2, 1, 5, 3)]):
            with self.assertRaises(ValueError):
                check(roots, tree, bases, wrong)
        with self.assertRaises(ValueError):
            check(roots, tree, bases[::-1], edges)

    def test_control_renumbering(self):
        cases = list(probe["controls"](LABELS, BONDS, 6))
        self.assertEqual([name for name, _, _ in cases], ["original", "swapped", "first-only"])
        _, labels, links = cases[1]
        np.testing.assert_array_equal(labels, np.repeat([1, 2, 3], [4, 3, 3]))
        self.assertEqual(links, [(i, i+1) for i in (5, 6, 7, 8, 9, 1, 2, 3)])
        self.assertEqual(audit["predicted_tree"](labels, links)[0], [3, 1])
        self.assertEqual(cases[2][2], BONDS[:5])
        np.testing.assert_array_equal(cases[2][1], LABELS[:6])
        with self.assertRaises(ValueError):
            list(probe["controls"](LABELS, BONDS, 5))

    def test_incomplete_or_bad_reference_output(self):
        for bad in ("", DUMP * 2, DUMP + "ERROR: invalid matrix", DUMP + " NaN",
                    DUMP + " %SCPARS-ERR", DUMP + "WARNING: unexpected",
                    DUMP.replace("Program stopped at:", ""),
                    DUMP.replace("More topology information", ""),
                    DUMP.replace("joints 1", "joints 2"),
                    DUMP.replace("Chain Number 1", "Chain Number 2"),
                    DUMP.replace("has 1 chains", "has 2 chains"),
                    DUMP.replace("Link 2", "Link 3"),
                    DUMP.replace("OUTATM = 4", "OUTATM = 5")):
            with self.subTest(bad=bad[-70:]), self.assertRaises(ValueError):
                probe["check_output"](bad, LABELS, BONDS, audit)

    def test_graph_input_has_no_integration_steps(self):
        commands = probe["commands"](LABELS, BONDS).splitlines()
        self.assertEqual([s for s in commands if "@" in s], ["structure @graph.mtf end"])
        self.assertIn("flag exclude * end", commands)
        start = commands.index("dyna tors")
        self.assertEqual(commands[start+1:start+3], ["nstep=0", "topology"])
        self.assertEqual(commands[-3:], ["end", "end", "stop"])


if __name__ == "__main__":
    unittest.main()
