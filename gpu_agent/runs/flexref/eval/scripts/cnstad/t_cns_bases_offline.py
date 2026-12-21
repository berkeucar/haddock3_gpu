"""Synthetic tests of the proposed rule. No CNS, private data or GPU."""
from pathlib import Path
import runpy
import unittest


predict = runpy.run_path(str(Path(__file__).with_name("cns_bases.py")))["predict_bases"]


class BaseSelection(unittest.TestCase):
    def test_joint_direction_and_input_order_are_irrelevant(self):
        for joints in ([(0, 1), (1, 2), (2, 3)], [(3, 2), (1, 0), (2, 1)]):
            self.assertEqual(predict([2, 4, 4, 2], joints), [2])

    def test_both_comparisons_are_required(self):
        # A larger leaf and a smaller branch each fail one comparison.
        self.assertEqual(predict([9, 3, 5, 2, 2], [(0, 1), (1, 2), (2, 3), (1, 4)]), [2])

    def test_scan_starts_across_all_remaining_components(self):
        chains = [(0, 1), (1, 2), (3, 4), (4, 5)]
        self.assertEqual(predict([12, 5, 10], chains[:2]), [0])
        self.assertEqual(predict([12, 5, 10, 2, 3, 2], chains), [1, 4])
        self.assertEqual(predict([2, 3, 2, 12, 5, 10], chains), [3, 1])

    def test_ties_isolates_and_two_member_fallback(self):
        self.assertEqual(predict([40, 3, 3, 40], [(1, 2)]), [2, 3, 0])
        self.assertEqual(predict([2, 1, 2], [(0, 1), (1, 2)]), [2])
        self.assertEqual(predict([2, 2, 8], [(0, 1)]), [2, 1])

    def test_invalid_or_unsupported_forest(self):
        for sizes, joints in [
            ([], []), ([0], []), ([1], []), ([1, 1], [(0, 1)]),
            ([3], [(0, 0)]), ([3], [(-1, 0)]), ([3, 2], [(0, 1), (1, 0)]),
            ([3, 4, 5], [(0, 1), (0, 2), (1, 2)]),
        ]:
            with self.subTest(sizes=sizes, joints=joints), self.assertRaises(ValueError):
                predict(sizes, joints)


if __name__ == "__main__":
    unittest.main()
