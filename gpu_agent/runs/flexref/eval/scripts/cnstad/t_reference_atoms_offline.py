"""Synthetic selection and weighting regressions. No CNS or model data."""
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

import numpy as np


plan = runpy.run_path(str(Path(__file__).with_name("reference_atoms.py")))["reference_plan"]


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


if __name__ == "__main__":
    unittest.main()
