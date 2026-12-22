"""CPU-only checks of native flexref base selection on synthetic forests."""
from pathlib import Path
from random import Random
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
audit = runpy.run_path(str(HERE / "audit_reassignment.py"))
build = audit["topology"].build_tree
CHAINS = [(0, 1), (1, 2), (3, 4), (4, 5)]


def forest(sizes, joints, **kwargs):
    """Represent each group by a path, joining groups at their first points."""
    labels = np.repeat(np.arange(len(sizes)), sizes)
    starts = np.cumsum([0] + sizes[:-1]) + 1
    bonds = [(i, i+1) for i in range(1, len(labels)) if labels[i-1] == labels[i]]
    bonds.extend((starts[a], starts[b]) for a, b in joints)
    ff = SimpleNamespace(top=audit["FixedGroups"](len(labels), bonds), dihe_k=(), impr_k=())
    tree = build(ff, labels, **kwargs)
    np.testing.assert_array_equal(tree.group, labels)
    return tree


class TreeBases(unittest.TestCase):
    def test_component_context_changes_the_winner(self):
        self.assertEqual(forest([12, 5, 10], CHAINS[:2]).bases, [0])
        both = forest([12, 5, 10, 2, 3, 2], CHAINS)
        self.assertEqual(both.bases, [1, 4])
        np.testing.assert_array_equal(both.parent, [1, -1, 1, 4, -1, 4])
        swapped = forest([2, 3, 2, 12, 5, 10], CHAINS)
        self.assertEqual(swapped.bases, [3, 1])
        np.testing.assert_array_equal(swapped.order, [3, 4, 5, 1, 0, 2])
        np.testing.assert_array_equal(swapped.parent, [1, -1, 1, -1, 3, 4])
        np.testing.assert_array_equal(swapped.j_in, [2, -1, 2, -1, 7, 19])
        np.testing.assert_array_equal(swapped.j_out, [0, -1, 5, -1, 19, 24])
        self.assertEqual(swapped.ndof, 16)

    def test_degree_size_ties_isolates_and_fallback(self):
        for sizes, links, expected in [
            ([9, 3, 5, 2, 2], [(0, 1), (1, 2), (2, 3), (1, 4)], [2]),
            ([40, 3, 3, 40], [(1, 2)], [2, 3, 0]),
            ([2, 1, 2], CHAINS[:2], [2]),
            ([2, 2, 8], [(0, 1)], [2, 1]),
            ([3, 3, 3], [], [2, 1, 0]),
        ]:
            with self.subTest(sizes=sizes):
                self.assertEqual(forest(sizes, links).bases, expected)
                self.assertEqual(forest(sizes, [(b, a) for a, b in reversed(links)]).bases,
                                 expected)

    def test_random_forests_against_pinned_diagnostic(self):
        rng = Random(7903)
        for n in range(1, 25):
            for _ in range(12):
                links = [(i, rng.randrange(i)) for i in range(1, n) if rng.randrange(4)]
                rng.shuffle(links)
                sizes = [rng.randrange(2, 9) for i in range(n)]
                expected = audit["predict_bases"](sizes, links)
                tree = forest(sizes, links)
                self.assertEqual(tree.bases, expected, (sizes, links))
                self.assertEqual([g for g in tree.order if tree.parent[g] < 0], expected)
                self.assertEqual(len(set(tree.order)), n)
                self.assertEqual(tree.njoints, len(links))
                self.assertEqual(tree.cut, [])
                for a, b in links:
                    self.assertTrue(tree.parent[a] == b or tree.parent[b] == a)

    def test_refuse_invalid_forest_or_callback(self):
        with self.assertRaisesRegex(ValueError, "isolated singleton"):
            forest([3, 1], [])
        with self.assertRaisesRegex(ValueError, "outside its component"):
            forest([3, 4], [], base_pref=lambda component: 1)
        choose = audit["topology"]._ordered_bases
        with self.assertRaisesRegex(ValueError, "forest"):
            choose([3, 3], [[(1, 0, 3), (1, 1, 4)], [(0, 3, 0), (0, 4, 1)]], None)
        with self.assertRaisesRegex(ValueError, "no suitable"):
            choose([1, 1], [[(1, 0, 1)], [(0, 1, 0)]], None)

    def test_order_sensitive_replay_and_legacy_control(self):
        labels = np.repeat([1, 2, 3], [4, 3, 3])
        bonds = [(i, i + 1) for i in range(1, 10) if i != 4]
        roots, tree = audit["predicted_tree"](labels, bonds)
        self.assertEqual(roots, [3, 1])
        self.assertEqual(audit["largest_tree"](labels, bonds).bases, [0, 1])
        check = audit["check_prediction"]
        edges = [(3, 2, 8, 7)]
        check(roots, tree, [3, 1], edges)
        with patch.object(tree, "bases", tree.bases[::-1]), self.assertRaises(ValueError):
            check(roots, tree, [3, 1], edges)
        with patch.object(tree, "order", tree.order[::-1]), self.assertRaises(ValueError):
            check(roots, tree, [3, 1], edges)

    def test_velocity_control_still_uses_the_opposite_end_of_a_tie(self):
        probe = runpy.run_path(str(HERE / "probe_velocities.py"))
        labels = np.repeat([1, 2], 3)
        bonds = [(1, 2), (2, 3), (4, 5), (5, 6), (1, 4)]
        _, tree = audit["predicted_tree"](labels, bonds)
        _, points = audit["FIXTURE"]["branch"]()
        x = points[:6]
        v = np.zeros_like(x)
        v[3:, 0] = 1.
        _, result = probe["candidate"](audit, tree, bonds, x, v, 0.)
        expected = np.tile([1., 0., 0.], (6, 1))
        np.testing.assert_allclose(result, expected, atol=1e-12, rtol=0.)
        differences = probe["negative_control"](audit, labels, bonds, x, v, expected, result)
        np.testing.assert_allclose(differences, [1., 1.], atol=1e-12, rtol=0.)

    def test_base_slots_in_reordered_padded_batches(self):
        with patch.object(sys, "path", [str(audit["FIXTURE"]["GPU"].parent), *sys.path]):
            from gpu.batch_tad import TADBatchTree

        trees = [forest([2, 3, 2, 12, 5, 10], CHAINS), forest([12, 5, 17], CHAINS[:2])]
        masses = np.ones(34)
        for order in (trees, trees[::-1]):
            batch = TADBatchTree(order, masses, device="cpu")
            for b, tree in enumerate(order):
                single = audit["tad"].TADSystem(tree, masses, device="cpu")
                slots = batch.base_g[b, :single.nb]
                np.testing.assert_array_equal(slots, tree.bases)
                np.testing.assert_array_equal(batch.root_slot[b, slots], np.arange(single.nb))
                np.testing.assert_array_equal(slots[batch.root_slot[b, :single.G]], single.root)
                np.testing.assert_array_equal(batch.anc[b, :single.G][:, batch.valid[b]], single.anc)
                np.testing.assert_array_equal(batch.jg[b, :single.nj], single.jg)
                self.assertEqual(batch.valid[b].sum().item(), single.ndof)


if __name__ == "__main__":
    unittest.main()
