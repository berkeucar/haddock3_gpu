"""Exercise flexref's native fit plans on synthetic CPU trees only."""
from itertools import product
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
audit = runpy.run_path(str(HERE / "audit_reassignment.py"))
numbering = runpy.run_path(str(HERE / "probe_numbering.py"))
probe = numbering["REF"]
velocity = probe["VELOCITY"]
plan = audit["tad"].reassign_plan
Tree = audit["topology"].Tree


def fork():
    # Group 1 has a singleton child and a larger child. Group 2 borrows
    # the last point of group 4 while lending its own point to group 1.
    return Tree(np.repeat(range(5), [3, 1, 1, 3, 3]), np.array([-1, 0, 1, 1, 2]),
                np.array([-1, 0, 3, 3, 4]), np.array([-1, 3, 4, 5, 10]),
                np.arange(5), [0], [(3, 8)])


BONDS = [(0, 3), (3, 4), (3, 5), (10, 4)]


class NativeReferences(unittest.TestCase):
    def test_shared_points_and_ignored_edges(self):
        tree = fork()
        # Include an internal edge and a cut next to the singleton.
        links = np.array(BONDS + [(1, 2), (8, 3)])
        points, weights = plan(tree, iter(links))
        np.testing.assert_array_equal(points[1], [3, 4])
        np.testing.assert_array_equal(points[2], [4, 10])
        np.testing.assert_array_equal(weights[1], [1., .5])
        np.testing.assert_array_equal(weights[2], [.5, .5])
        np.testing.assert_array_equal(weights[3], [1., 1., 1.])
        np.testing.assert_array_equal(weights[4], [1., 1., .5])
        np.testing.assert_array_equal(links, BONDS + [(1, 2), (8, 3)])

    def test_pinned_branches_and_interleaved_graphs(self):
        graphs = [(group, bonds) for _, _, _, group, bonds in probe["branch_cases"]()]
        graphs.extend(probe["interleaved"](s) for s in range(10))
        graphs.extend(numbering["bridge"](*f) for f in product((False, True), repeat=3))
        graphs.extend(numbering["independent"](s) for s in range(110, 142))
        self.assertEqual(len(graphs), 82)
        for group, bonds in graphs:
            _, tree, (points, weights) = probe["prepare"](audit, group, bonds)
            counts = np.bincount(np.concatenate(points))
            for g, (ids, w) in enumerate(zip(points, weights, strict=True)):
                own = np.flatnonzero(tree.group == g)
                np.testing.assert_array_equal(ids[:len(own)], own)
                self.assertEqual(len(ids), max(2, len(own)))
                np.testing.assert_array_equal(w, 1. / counts[ids])

    def test_observable_triangle_weights_through_scalar_projection(self):
        for order in ((0, 1), (1, 0)):
            for reverse in ((), (0,), (1,), (0, 1)):
                group, bonds = probe["branch"]((3, 3), order, reverse, None)
                _, tree = audit["predicted_tree"](group, bonds)
                x = np.random.default_rng(261).normal(size=(len(group), 3))
                x[9:11] = [[-1, 0, 0], [0, 0, 0]]
                x[11:] = [[0, 0, 1], [1, 0, 1], [0, 1, 1],
                          [0, 0, -1], [1, 0, -1], [0, 1, -1]]
                v = np.zeros_like(x)
                v[[11, 14], 1] = 1.
                _, result = velocity["candidate"](audit, tree, bonds, x, v, 0.)
                for i, start in enumerate((11, 14)):
                    ids = slice(start, start+3)
                    inferred = probe["triangle_weight"](v[ids], result[ids])
                    self.assertAlmostEqual(inferred, .5 if i == order[-1] else 1., places=12)

    def test_legacy_control_preserves_orientation_and_unshared_copy(self):
        group, bonds = probe["branch"]((3, 3), (0, 1), (1,), None)
        _, tree, (points, weights) = probe["prepare"](audit, group, bonds)
        old, old_weights = velocity["legacy_plan"](tree, bonds)
        np.testing.assert_array_equal(points[1], [10, 14])
        np.testing.assert_array_equal(weights[1], [1., .5])
        np.testing.assert_array_equal(old[1], [10, 11])
        np.testing.assert_array_equal(old_weights[1], [1., 1.])
        np.testing.assert_array_equal(old_weights[2], [.5, 1., 1.])
        with patch.object(audit["tad"], "reassign_plan", return_value=(old, old_weights)):
            with self.assertRaisesRegex(ValueError, "native points"):
                probe["prepare"](audit, group, bonds)
        weights[1][-1] = 1.
        with patch.object(audit["tad"], "reassign_plan", return_value=(points, weights)):
            with self.assertRaisesRegex(ValueError, "native weights"):
                probe["prepare"](audit, group, bonds)

    def test_reject_incomplete_or_inconsistent_inputs(self):
        for bad in (BONDS[1:], BONDS[:-1], BONDS + [(4, 3)], BONDS + [(-1, 0)],
                    BONDS + [(0, 11)], BONDS + [(5, 5)]):
            with self.subTest(bonds=bad), self.assertRaises(ValueError):
                plan(fork(), bad)
        for name, i, value in (("group", 0, -1), ("group", 0, 5), ("parent", 1, -1),
                               ("parent", 3, 8), ("j_in", 2, 0), ("j_out", 4, -1)):
            tree = fork()
            getattr(tree, name)[i] = value
            with self.subTest(field=name, i=i), self.assertRaises(ValueError):
                plan(tree, BONDS)
        tree = fork()
        tree.group[tree.group == 3] = 4
        with self.assertRaisesRegex(ValueError, "empty rigid group"):
            plan(tree, BONDS)
        tree = fork()
        tree.parent[4], tree.j_in[4] = 0, 2
        with self.assertRaisesRegex(ValueError, "singleton without a child"):
            plan(tree, BONDS[:3] + [(2, 10)])


if __name__ == "__main__":
    unittest.main()
