"""Synthetic selection and weighting regressions. No CNS or model data."""
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

import numpy as np


plan = runpy.run_path(str(Path(__file__).with_name("reference_atoms.py")))["reference_plan"]
probe = runpy.run_path(str(Path(__file__).with_name("probe_references.py")))


def fixture():
    # A singleton connecting a base and two three-point children.
    return SimpleNamespace(group=np.repeat(range(4), [3, 1, 3, 3]),
                           parent=np.array([-1, 0, 1, 1]),
                           j_in=np.array([-1, 0, 3, 3]),
                           j_out=np.array([-1, 3, 4, 7]))


class ReferencePlan(unittest.TestCase):
    def test_order_not_endpoint_orientation(self):
        for order, selected in [([(3, 4), (7, 3)], 7), ([(3, 7), (4, 3)], 4)]:
            for a, b in (order[0], order[0][::-1]):
                for c, d in (order[1], order[1][::-1]):
                    points, weights = plan(fixture(), [(a, b), (0, 3), (1, 2), (c, d)])
                    np.testing.assert_array_equal(points[1], [3, selected])
                    for ids, w in zip(points, weights):
                        np.testing.assert_array_equal(w, np.where(ids == selected, .5, 1.))

    def test_singleton_priority_and_sharing_on_both_sides(self):
        tree = fixture()
        tree.group = np.repeat(range(5), [3, 1, 1, 3, 3])
        tree.parent = np.array([-1, 0, 1, 1, 2])
        tree.j_in = np.array([-1, 0, 3, 3, 4])
        tree.j_out = np.array([-1, 3, 4, 5, 10])
        points, weights = plan(tree, [(0, 3), (3, 4), (3, 5), (10, 4)])
        np.testing.assert_array_equal(points[1], [3, 4])
        np.testing.assert_array_equal(weights[1], [1., .5])
        np.testing.assert_array_equal(points[2], [4, 10])
        np.testing.assert_array_equal(weights[2], [.5, .5])
        np.testing.assert_array_equal(weights[3], [1., 1., 1.])
        np.testing.assert_array_equal(weights[4], [1., 1., .5])

    def test_inconsistent_or_incomplete_joints(self):
        bonds = [(0, 3), (3, 4), (7, 3)]
        for bad in (bonds[:-1], bonds + [(4, 3)]):
            with self.assertRaises(ValueError):
                plan(fixture(), bad)
        tree = fixture()
        tree.j_out[3] = 4
        with self.assertRaises(ValueError):
            plan(tree, bonds)

    def test_last_record_with_multiple_singleton_children(self):
        group, bonds = probe["branch"]((1, 1, 3), (1, 0, 2), (0,), None)
        tree = SimpleNamespace(group=group-1, parent=np.array([-1, 0, 1, 2, 1, 4, 1]),
                               j_in=np.array([-1, 9, 10, 11, 10, 15, 10]),
                               j_out=np.array([-1, 10, 11, 12, 15, 16, 19]))
        points, weights = plan(tree, [(a-1, b-1) for a, b in bonds])
        np.testing.assert_array_equal(points[1], [10, 11])
        np.testing.assert_array_equal(weights[2], [.5, .5])
        np.testing.assert_array_equal(weights[4], [1., .5])

    def test_analytical_angular_weight_and_degenerate_data(self):
        v = np.zeros((3, 3))
        v[0, 1] = 1.
        for omega, weight in ((-1/6, .5), (-1/4, 1.)):
            out = np.array([[0., 0., 0.], [0., omega, 0.], [-omega, 0., 0.]])
            self.assertAlmostEqual(probe["triangle_weight"](v, out + 3.), weight)
        with self.assertRaises(ValueError):
            probe["triangle_weight"](v*0, v*0)
        with self.assertRaises(ValueError):
            probe["triangle_weight"](v, v)

    def test_interleaving_can_change_the_physical_base(self):
        # CNS group numbers 1,2,3 correspond to first-member labels 3,1,2.
        # Comparing the numeric root ID 3 alone misses this disagreement.
        group, bonds = probe["interleaved"](0)
        self.assertEqual(sorted(np.bincount(group)[1:]), [1, 8, 8, 8])
        junction = np.flatnonzero(group == 4).item()+1
        leaves = {group[a-1]: a for i, j in bonds for a, b in ((i, j), (j, i))
                  if b == junction}
        edges = [(3, 4, leaves[2], junction), (4, 1, junction, leaves[3]),
                 (4, 2, junction, leaves[1])]
        identify = probe["physical_base"]
        self.assertEqual(identify(group, bonds, [3], edges), (2, True))
        with self.assertRaises(ValueError):
            identify(group, bonds, [3], edges[:-1])
        with self.assertRaises(ValueError):
            identify(group, bonds, [3], edges[:2] + [(4, 1, junction, leaves[1])])

    def test_coefficient_records_match_links_and_weights(self):
        text = """Tree 1 has 2 chains
Chain Number 1
Link 1 is group 1
Link 2 is group 2
Link 3 is group 3
Chain Number 2
Link 1 is group 2
Link 2 is group 4
More topology information
Tree number 1
Chain number 1
Link 2: COEFIN = 1.0 COEFOUT = 0.5
Link 3: COEFIN = 1.0 COEFOUT = 1.0
Chain number 2
Link 2: COEFIN = 0.5 COEFOUT = 1.0
"""
        edges = [(1, 2, 1, 4), (2, 3, 4, 5), (2, 4, 4, 8)]
        tree = fixture()
        proposed = plan(tree, [(0, 3), (3, 4), (3, 7)])
        verify = probe["check_links"]
        counts = verify(tree, proposed, text, edges)
        self.assertEqual(counts, {(1., .5): 1, (1., 1.): 1, (.5, 1.): 1})
        for bad in (text.replace("COEFIN = 0.5", "COEFIN = 1.0"),
                    text.replace("Chain number 2", "Chain number 1"),
                    text.replace("Link 3:", "Link 2:"),
                    text.replace("COEFOUT = 0.5", "COEFOUT = 1.0"),
                    text.rsplit("Link 2:", 1)[0], text + "Link 2: COEFIN = 0.5 COEFOUT = 1.0"):
            with self.assertRaises(ValueError):
                verify(tree, proposed, bad, edges)
        with self.assertRaises(ValueError):
            verify(tree, proposed, text, edges[::-1])


if __name__ == "__main__":
    unittest.main()
