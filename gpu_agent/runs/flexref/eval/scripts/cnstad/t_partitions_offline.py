"""Frozen numeric examples from the 3105ef38 synthetic partition probes.

AI-written review checks, no calls to CNS or development inputs. Check
the shared selector and stream against the independent reference rule.
"""
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

probe = runpy.run_path(str(Path(__file__).resolve().with_name("probe_partitions.py")))
Case, Result = probe["Case"], probe["Result"]


class PartitionReference(unittest.TestCase):
    def check(self, case, held, retries, following):
        result = probe["reconstruct"](case)
        self.assertEqual(result.held, held)
        self.assertEqual(result.retries, retries)
        self.assertAlmostEqual(result.following, following, delta=1e-15)

    def test_redraw_entire_partition_and_check_all_bins(self):
        self.check(Case(3, 2, 3), (2, 3), 1, 0.141133844437342)
        # The requested last bin is populated on the first pass. Another
        # empty bin forces a retry even though that first test set exists.
        self.check(Case(4, 3, 12345), (3,), 1, 0.914130025734104)
        self.check(Case(8, 4, 12345), (1, 2, 7), 3, 0.982206754908419)

    def test_ten_retries_then_use_final_pass(self):
        self.check(Case(11, 10, 12345), (1, 6), 10, 0.790684219536788)

    def test_equal_count_still_consumes_uniforms(self):
        self.check(Case(1, 1, 3), (1,), 0, 0.394613352669104)
        self.check(Case(2, 2, 1), (2,), 0, 0.755605299676240)
        self.check(Case(3, 3, 12345), (3,), 0, 0.035878593912185)

    def test_zero_seed_and_rounded_bin_boundary(self):
        self.check(Case(6, 2, 0), (4, 6), 0, 0.542654877441350)
        self.check(Case(6, 2, 56411854), (2, 5, 6), 0, 0.021377623385382)

    def test_underfilled_or_disabled_partition(self):
        self.check(Case(0, 2, 3), (), 0, 0.000023479107079)
        self.check(Case(1, 2, 1), (), 10, 0.830965321347669)
        self.check(Case(2, 3, 1), (), 10, 0.846166865290835)
        self.check(Case(1, 2, 1, False), (), 0, 0.131537784223035)
        self.check(Case(3, 2, 1, False), (), 0, 0.000007826369026)

    def test_current_production_controls(self):
        cases = list(probe["synthetic"]())
        self.assertEqual(len(cases), 80)
        for case, (held, following) in zip(cases, probe["implemented"](cases), strict=True):
            expected = probe["reconstruct"](case)
            self.assertEqual(held, expected.held, case)
            self.assertEqual(following, expected.following, case)

    def test_fail_on_broken_observation(self):
        cases = [Case(3, 2, 3)]
        trace = """BEGINCASE 0
Test set with 0 constraints! New trial...
NROWS 3
FOLLOWING 0.141133844437342
$$$$ working set $$$$
==== restraint 1 ====
$$$$ test set (TEST= 2) $$$$
==== restraint 2 ====
==== restraint 3 ====
ENDCASE 0
"""
        parse = probe["parse"]
        self.assertEqual(parse(trace, cases), [Result((2, 3), 1, 0.141133844437342)])
        for damaged in (trace + trace, trace.replace("ENDCASE 0", ""), trace.replace("3 ====", "2 ===="),
                        trace.replace("NROWS 3", "NROWS 2"), trace.replace("TEST= 2", "TEST= 1"),
                        trace.replace("0.141133844437342", "NaN"), trace.replace("==== restraint 2 ====", "")):
            with self.assertRaises(ValueError):
                parse(damaged, cases)

    def test_reject_correct_count_with_wrong_membership_or_stream(self):
        compare = probe["compare"]
        for obs in (Result((1, 3), 1, 0.141133844437342), Result((2, 3), 1, 0.5),
                    Result((2, 3), 0, 0.141133844437342)):
            with patch.dict(compare.__globals__, reference=lambda cases: [obs]), \
                    self.assertRaisesRegex(ValueError, "reference discrepancy"):
                compare("synthetic", [Case(3, 2, 3)], True)

    def test_only_fixed_numeric_cases_reach_cns_commands(self):
        for args in ((33, 2, 1), (3, 21, 1), (3, 0, 3), (3, 2, "1\nstop"), (3, 2, 1, 0)):
            with self.assertRaises(ValueError):
                Case(*args)
