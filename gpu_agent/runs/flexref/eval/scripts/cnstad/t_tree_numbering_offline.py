"""Check native flexref group indices on synthetic graphs, CPU only."""
from itertools import combinations, product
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
probe = runpy.run_path(str(HERE / "probe_numbering.py"))
build = audit["topology"].build_tree


def graph(n, bonds):
    top = audit["FixedGroups"](n, bonds)
    top.bonds = np.asarray(top.bonds, dtype=np.int64).reshape(-1, 2)
    return SimpleNamespace(top=top, dihe_k=(), impr_k=())


class TreeNumbering(unittest.TestCase):
    def test_against_literal_global_replacement(self):
        # No union-find or diagnostic labels in this independent check.
        rng = Random(81252)
        for n in range(1, 18):
            pairs = list(combinations(range(n), 2))
            for _ in range(64):
                ordered = rng.sample(pairs, rng.randint(0, min(len(pairs), 2*n)))
                links = [e if rng.randrange(2) else e[::-1] for e in ordered]
                labels = [None] * n
                for i in range(n):
                    if labels[i] is None:
                        labels[i] = i
                    for a, b in links:
                        if min(a, b) != i:
                            continue
                        j = max(a, b)
                        if labels[j] is None:
                            labels[j] = labels[i]
                        else:
                            labels = [labels[j] if x == labels[i] else x for x in labels]
                live = sorted(set(labels))
                expected = [live.index(x) for x in labels]
                ff = graph(n, [(a+1, b+1) for a, b in links])
                # Preserve numbering coverage even on unsupported forests.
                neighbors = [[] for _ in range(n)]
                for a, b in links:
                    neighbors[a].append(b)
                    neighbors[b].append(a)
                numbered = audit["topology"]._number_groups(labels, neighbors, set())
                self.assertEqual(numbered.tolist(), expected, (n, links))
                sizes = np.bincount(expected)
                if 1 in sizes:
                    with self.assertRaisesRegex(ValueError, "isolated singleton"):
                        build(ff, [123] * n)
                    continue
                tree = build(ff, [123] * n)
                self.assertEqual(tree.group.tolist(), expected, (n, links))
                self.assertEqual(tree.bases, sorted(range(len(live)),
                                                    key=lambda g: (sizes[g], g), reverse=True))
                self.assertEqual(tree.njoints, 0)

    def test_native_ids_before_default_base_tie_and_traversal(self):
        for flags in product((False, True), repeat=3):
            group, bonds = probe["bridge"](*flags)
            tree = build(graph(len(group), bonds), group)
            # Swapping records changes the winning physical group. Flipping
            # the endpoints of either bond leaves the result unchanged.
            root, other = (1, 0) if flags[0] else (0, 1)
            expected = np.where(group == group[root], 1, np.where(group == 3, 2, 0))
            np.testing.assert_array_equal(tree.group, expected)
            self.assertEqual(tree.bases, [1])
            np.testing.assert_array_equal(tree.parent, [2, -1, 1])
            np.testing.assert_array_equal(tree.order, [1, 2, 0])
            np.testing.assert_array_equal(tree.j_in, [10, -1, root])
            np.testing.assert_array_equal(tree.j_out, [other, -1, 10])

    def test_pinned_graphs_and_first_member_negative_controls(self):
        cases = [
            ([probe["REF"]["interleaved"](s) for s in range(10)], (7, 4)),
            ([probe["bridge"](*f) for f in product((False, True), repeat=3)], (4, 4)),
            ([probe["independent"](s) for s in range(110, 142)], (9, 5)),
        ]
        for graphs, expected_errors in cases:
            label_errors = base_errors = 0
            for partition, bonds in graphs:
                expected = audit["number_groups"](partition, bonds)
                # Exercise the path with no diagnostic callback.
                tree = build(graph(len(partition), bonds), partition)
                np.testing.assert_array_equal(tree.group + 1, expected)
                self.assertFalse(tree.cut)
                roots = audit["predicted_roots"](expected, bonds)
                self.assertEqual(roots, [g + 1 for g in tree.bases])
                largest = audit["largest_tree"](partition, bonds)
                self.assertEqual(largest.bases, [np.argmax(np.bincount(tree.group))])
                labels = {}
                old = np.array([labels.setdefault(g, len(labels) + 1) for g in partition])
                old_roots = audit["predicted_roots"](old, bonds)
                label_errors += int(not np.array_equal(old, expected))
                base_errors += int(not np.array_equal(old == old_roots[0], expected == roots[0]))
            self.assertEqual((label_errors, base_errors), expected_errors)

    def test_number_after_merges_splits_and_cuts(self):
        group, bonds = probe["bridge"](False, False, False)
        expected = np.array([1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 2])
        # Final membership is identical when atom 3 joins as a terminal,
        # or the two pieces are joined by a stiff central bond.
        for stiff in (False, True):
            ff = graph(len(group), bonds + [(1, 2)])
            lab = group.copy()
            if stiff:
                lab[[2, 5]] = 9
                ff.top.diheds = [(4, 3, 5, 2)]
                ff.dihe_k = [24.]
            else:
                lab[2] = -1
            tree = build(ff, lab)
            np.testing.assert_array_equal(tree.group, expected)
            self.assertEqual(tree.cut, [(0, 1)])
            self.assertEqual(tree.njoints, 2)
        # A single input label can also split into multiple components.
        tree = build(graph(6, [(1, 5), (2, 4), (3, 6)]), np.full(6, 7))
        np.testing.assert_array_equal(tree.group, [0, 1, 2, 1, 0, 2])
        self.assertEqual(tree.bases, [2, 1, 0])

    def test_invalid_graphs(self):
        for bonds in ([(1, 1)], [(0, 2)], [(1, 3)], [(2, 1), (1, 2)]):
            with self.subTest(bonds=bonds), self.assertRaises(ValueError):
                build(graph(2, bonds), [7, 7])
        with self.assertRaises(ValueError):
            build(graph(0, []), [])
        with self.assertRaisesRegex(ValueError, "disconnected"):
            audit["topology"]._number_groups([0, 0], [[1], [0]], {(0, 1)})

    def test_single_and_padded_batch_indices_on_cpu(self):
        # Import just the local GPU package, bypassing HADDOCK initialization.
        with patch.object(sys, "path", [str(audit["FIXTURE"]["GPU"].parent), *sys.path]):
            from gpu.batch_tad import TADBatchTree

        trees = []
        for swapped in (False, True):
            group, bonds = probe["bridge"](swapped, False, True)
            trees.append(build(graph(len(group), bonds), group))
        trees.append(build(graph(len(group), bonds), np.ones_like(group)))
        masses = np.arange(1., 12.)
        batch = TADBatchTree(trees, masses, device="cpu")
        for b, tree in enumerate(trees):
            single = audit["tad"].TADSystem(tree, masses, device="cpu")
            np.testing.assert_array_equal(batch.group[b], tree.group)
            np.testing.assert_array_equal(batch.base_g[b], tree.bases)
            np.testing.assert_array_equal(batch.gmass[b, :tree.ngroups], single.gmass)
            np.testing.assert_array_equal(batch.anc[b, :tree.ngroups, :tree.ndof], single.anc)
            for name in ("jg", "jpar", "jin", "jout"):
                np.testing.assert_array_equal(getattr(batch, name)[b, :tree.njoints],
                                              getattr(single, name))


if __name__ == "__main__":
    unittest.main()
