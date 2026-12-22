"""Synthetic group-numbering checks. No CNS or development data."""
from itertools import product
from pathlib import Path
import runpy
import unittest

import numpy as np


HERE = Path(__file__).resolve().parent
number_groups = runpy.run_path(str(HERE / "cns_numbering.py"))["number_groups"]


class Numbering(unittest.TestCase):
    def test_bridging_two_partial_groups(self):
        # At 4, points 5 and 6 already carry labels from 1 and 3.
        # Point 2 belongs to an intervening group. The winning label
        # determines which group is numbered first after compaction.
        partition = [7, 8, 7, 7, 7, 7]
        for left, right in product(((4, 5), (5, 4)), ((4, 6), (6, 4))):
            links = [(1, 5), (3, 6)]
            np.testing.assert_array_equal(number_groups(partition, links + [left, right]),
                                          [2, 1, 2, 2, 2, 2])
            np.testing.assert_array_equal(number_groups(partition, links + [right, left]),
                                          [1, 2, 1, 1, 1, 1])

    def test_later_merge_propagates_and_compacts(self):
        partition = [51, 9, 51, 7, 51, 51, 51, 9, 51]
        bonds = [(1, 6), (3, 7), (5, 6), (5, 7), (2, 8), (6, 9), (4, 9)]
        expected = [2, 1, 2, 3, 2, 2, 2, 1, 2]
        np.testing.assert_array_equal(number_groups(partition, bonds), expected)
        np.testing.assert_array_equal(number_groups(expected, bonds), expected)

    def test_preserve_singletons_cycles_and_separate_components(self):
        ids = [14, 6, 14, 4, 6, 14, 8]
        bonds = [(1, 3), (3, 6), (6, 1), (5, 2), (2, 4), (4, 6)]
        np.testing.assert_array_equal(number_groups(ids, bonds), [1, 2, 1, 3, 2, 1, 4])

    def test_invalid_partition_or_bonds(self):
        for ids, bonds in [
            ([], []), ([[1]], []), ([1.2], []), ([1, 2, 1], [(1, 2), (2, 3)]),
            ([1, 1], [(0, 1)]), ([1, 1], [(1, 3)]), ([1], [(1, 1)]),
            ([1, 1], [(1., 2)]), ([1, 1], [(1, 2), (2, 1)]),
        ]:
            with self.subTest(ids=ids, bonds=bonds), self.assertRaises(ValueError):
                number_groups(ids, bonds)


if __name__ == "__main__":
    unittest.main()
