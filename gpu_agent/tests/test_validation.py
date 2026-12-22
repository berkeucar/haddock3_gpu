"""Offline evaluator and collector tests. Only generated tables in temporary trees."""
import contextlib
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

GA = Path(__file__).resolve().parents[1]
METRICS = {"em_score_median": "level", "em_paired_dscore_median": "level",
           "em_lrmsd_median": "level", "em_paired_lrmsd_median": "distance"}
PAIRS = [f"fixture_{i:02d}" for i in range(16)]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def statistics(stochastic=False):
    rows = []
    for i, pair in enumerate(PAIRS):
        for metric, kind in METRICS.items():
            if kind == "distance":
                values = (0, 0.3 if stochastic else 0, 0.1)
            else:
                delta = (1 if i % 2 else -1) * (i + 1) / 20
                values = (1, 1 + delta if stochastic else 1, 1 + delta / 5)
            for arm, value in zip(("cpu_orig", "cpu_reseed", "gpu"), values):
                rows.append(dict(pair=pair, metric=metric, arm=arm, value=value))
    return pd.DataFrame(rows)


class Validation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "panels").mkdir()
        (self.root / "panels/validation_pairs.txt").write_text("\n".join(PAIRS))
        analysis = self.root / "analysis"
        (analysis / "out").mkdir(parents=True)
        for name in ("evaluate.py", "collect_metrics.py", "stage_timing.py", "model_identity.py"):
            shutil.copy(GA / "analysis" / name, analysis)
        self.e = load(analysis / "evaluate.py")
        self.c = load(analysis / "collect_metrics.py")
        self.cpu = analysis / "out/per_run_stage_seconds.csv"
        pd.DataFrame(dict(run=PAIRS, module="emref", occurrence=1, set="results",
                          seconds=50.0)).to_csv(self.cpu, index=False)
        self.perf = pd.DataFrame(dict(pair=PAIRS, module="emref", gpu_seconds=10.0,
                                      util_median=70.0, mem_peak_mib=23000.0))

    def evaluate(self, frame, expected, mode="stats", stage="emref", revision=None):
        path = self.root / "input.csv"
        frame.to_csv(path, index=False)
        out = Path(tempfile.mkdtemp(dir=self.root))
        args = ["evaluate", mode, "--stage", stage, "--out", str(out),
                "--pairs" if mode == "stats" else "--perf", str(path)]
        # Exercise the statistical calculations independently of Slurm provenance.
        # test_takeover.py exercises the real attempt verifier in a dummy checkout.
        def evidence(a):
            if revision:
                a.evidence = {"validation_inputs": {"revision": revision}}

        with patch.object(sys, "argv", args), patch.object(self.e, "verify_attempt", evidence), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                self.e.main()
        report = json.loads((out / f"{mode}.json").read_text())
        self.assertEqual(report["verdict"], expected, report)
        self.assertEqual(result.exception.code, {"PASS": 0, "FAIL": 1, "REVIEW": 2}[expected])
        return {row["metric"]: row for row in report["rows"] if "metric" in row}

    def test_deterministic_primary_set_and_tolerances(self):
        self.assertEqual(self.e.PRIMARY["emref"], METRICS)
        for prefix in ("em", "fr"):
            self.assertEqual(self.e.family(prefix + "_paired_dscore_median"), "score")
            self.assertEqual(self.e.family(prefix + "_air_median"), "air")
            self.assertEqual(self.e.family(prefix + "_frac_lrmsd5"), "frac")
        data = statistics()
        rows = self.evaluate(data, "PASS")
        for name, kind in METRICS.items():
            row = rows[name]
            self.assertTrue(row["primary"] and row["deterministic"])
            self.assertEqual(row["type"], kind)
            self.assertEqual(row.get("margin", row.get("tolerance")),
                             0.25 if "lrmsd" in name else 1.0)
            self.assertEqual(row["alarm_at"], 5 if "lrmsd" in name else 10)
            self.assertNotIn("p_bias_adj", row)
            self.assertNotIn("p_tost_adj", row)
        data.loc[(data.metric == "em_lrmsd_median") & (data.arm == "gpu"), "value"] = 1.3
        rows = self.evaluate(data, "FAIL")
        self.assertEqual([k for k, row in rows.items() if not row["pass_"]], ["em_lrmsd_median"])

    def test_paired_score_uses_score_tolerance_and_noise_alarm(self):
        for stage, prefix in (("emref", "em"), ("flexref", "fr")):
            with self.subTest(stage=stage):
                frame = statistics()
                frame.metric = frame.metric.str.replace("em_", prefix + "_", regex=False)
                key = prefix + "_paired_dscore_median"
                mask = frame.metric == key
                frame.loc[mask, "value"] = 0.0
                frame.loc[mask & (frame.arm == "gpu"), "value"] = 1.5
                row = self.evaluate(frame, "FAIL", stage=stage)[key]
                self.assertEqual(row["margin"], 1.0)
                self.assertFalse(row["pass_"])
                frame.loc[mask, "value"] = 0.0
                frame.loc[mask & (frame.arm == "cpu_reseed"), "value"] = [-8.0, 8.0] * 8
                row = self.evaluate(frame, "REVIEW", stage=stage)[key]
                self.assertEqual(row["alarm_at"], 10.0)
                self.assertTrue(row["noise_alarm"] and row["pass_"])

    def test_integer_input_keeps_fractional_distance_tolerance(self):
        frame = statistics()
        frame["value"] = 0
        key = "em_paired_lrmsd_median"
        frame.loc[(frame.metric == key) & (frame.arm == "gpu"), "value"] = [0, 1] * 8
        integers = self.evaluate(frame, "PASS")[key]
        floats = self.evaluate(frame.astype({"value": float}), "PASS")[key]
        self.assertEqual(integers["tolerance"], 0.25)
        self.assertEqual(integers["p_disp"], floats["p_disp"])

    def test_distance_alarm_uses_median_and_reports_sample_spread(self):
        # Fifteen ones and a single 17 give sample SD 4, hence 1.5 × SD = 6.
        for stage, key in (("emref", "em_paired_lrmsd_median"),
                           ("flexref", "fr_paired_lrmsd_median"),
                           ("integration", "best_lrmsd_to_orig")):
            frame = pd.DataFrame(
                dict(pair=pair, metric=metric, arm=arm, value=0.0)
                for pair in PAIRS for metric in self.e.PRIMARY[stage]
                for arm in ("cpu_orig", "cpu_reseed", "gpu"))
            distance = frame.metric == key
            frame.loc[distance & (frame.arm == "gpu"), "value"] = 0.1
            for cpu, median, diagnostic, verdict in (
                    ([0] * 16, 0, 0, "PASS"),
                    ([5] * 16, 5, 0, "PASS"),
                    ([6] * 16, 6, 0, "REVIEW"),
                    ([1] * 15 + [17], 1, 6, "PASS")):
                with self.subTest(stage=stage, median=median):
                    frame.loc[distance & (frame.arm == "cpu_reseed"), "value"] = cpu
                    rows = self.evaluate(frame, verdict, stage=stage)
                    row = rows[key]
                    self.assertEqual(row["median_cpu"], median)
                    self.assertEqual(row["cpu_distance_k_sd_report_only"], diagnostic)
                    self.assertEqual(row["alarm_at"], 5.0)
                    self.assertEqual(row["noise_alarm"], median > 5)
                    self.assertTrue(row["pass_"])
                    for level in rows.values():
                        if level["type"] == "level":
                            self.assertNotIn("cpu_distance_k_sd_report_only", level)

    def test_distance_diagnostic_cannot_relax_the_paired_test(self):
        data = statistics()
        key = "em_paired_lrmsd_median"
        distance = data.metric == key
        data.loc[distance & (data.arm == "cpu_reseed"), "value"] = [1] * 15 + [17]
        data.loc[distance & (data.arm == "gpu"), "value"] = 2.0
        row = self.evaluate(data, "FAIL")[key]
        self.assertEqual(row["cpu_distance_k_sd_report_only"], 6.0)
        self.assertFalse(row["noise_alarm"])
        self.assertFalse(row["pass_"])

    def test_stochastic_holm_families_and_unadjusted_tost(self):
        data = statistics(True)
        with patch.object(self.e, "holm", wraps=self.e.holm) as adjust:
            rows = self.evaluate(data, "PASS")
        self.assertEqual([len(call.args[0]) for call in adjust.call_args_list], [3, 4])
        row = rows["em_lrmsd_median"]
        self.assertFalse(row["deterministic"])
        self.assertAlmostEqual(row["margin"], 1.5 * row["sd_d_cpu"])
        self.assertIn("p_disp_adj", row)
        self.assertIn("p_bias_adj", row)
        self.assertNotIn("p_tost_adj", row)
        mask = (data.metric == "em_lrmsd_median") & (data.arm == "gpu")
        self.assertAlmostEqual(row["p_tost"], self.e.tost_p(data.loc[mask, "value"] - 1, row["margin"]))
        data.loc[mask, "value"] = 3.0
        self.assertFalse(self.evaluate(data, "FAIL")["em_lrmsd_median"]["pass_"])

    def test_noise_alarm_review_and_failure_precedence(self):
        data = statistics(True)
        data.loc[(data.arm == "cpu_reseed") & (data.metric == "em_lrmsd_median"), "value"] *= 12
        rows = self.evaluate(data, "REVIEW")
        self.assertTrue(rows["em_lrmsd_median"]["noise_alarm"])
        self.assertTrue(all(row["pass_"] for row in rows.values()))
        data.loc[(data.arm == "gpu") & (data.metric == "em_score_median"), "value"] = 20
        self.evaluate(data, "FAIL")

    def test_incomplete_statistics_never_aggregate(self):
        data = statistics()
        for frame in (data[data.metric != "em_lrmsd_median"], data.iloc[:-1],
                      data[data.pair != PAIRS[0]], data[data.arm != "gpu"],
                      pd.concat([data, data.iloc[:1]]),
                      pd.concat([data, data.iloc[:1].assign(value=17)])):
            self.evaluate(frame, "FAIL")
        for value in (np.nan, np.inf, -np.inf):
            frame = data.copy()
            frame.loc[0, "value"] = value
            self.evaluate(frame, "FAIL")

    def test_performance_boundary_and_bad_records(self):
        self.evaluate(self.perf, "PASS", "perf")
        for frame in (self.perf.iloc[:-1], self.perf.assign(module="wrong"),
                      pd.concat([self.perf, self.perf.iloc[:1]]),
                      pd.concat([self.perf, self.perf.iloc[:1].assign(gpu_seconds=999)]),
                      self.perf.assign(gpu_seconds=0), self.perf.assign(gpu_seconds=10.1),
                      self.perf.assign(mem_peak_mib=23001), self.perf.assign(util_median=69.9)):
            self.evaluate(frame, "FAIL", "perf")
        for field in ("gpu_seconds", "util_median", "mem_peak_mib"):
            for value in (np.nan, np.inf, -np.inf):
                frame = self.perf.copy()
                frame.loc[0, field] = value
                self.evaluate(frame, "FAIL", "perf")
        cpu = pd.read_csv(self.cpu)
        for frame in (cpu.iloc[1:], pd.concat([cpu, cpu.iloc[:1]]), cpu.assign(seconds=np.inf)):
            frame.to_csv(self.cpu, index=False)
            self.evaluate(self.perf, "FAIL", "perf")

    def test_memory_limit_applies_only_to_the_flexref_revision(self):
        frame = self.perf.assign(mem_peak_mib=23001, revision="flexref_v2")
        self.evaluate(frame, "FAIL", "perf", "emref", "flexref_v2")
        pd.read_csv(self.cpu).assign(module="flexref").to_csv(self.cpu, index=False)
        frame["module"] = "flexref"
        self.evaluate(frame, "FAIL", "perf", "flexref")
        for peak, verdict in [(45776, "PASS"), (45777, "FAIL"), (49152, "FAIL")]:
            frame.loc[0, "mem_peak_mib"] = peak
            self.evaluate(frame, verdict, "perf", "flexref", "flexref_v2")
        for values in (dict(util_median=69.9), dict(gpu_seconds=10.1)):
            self.evaluate(frame.assign(mem_peak_mib=30000, **values), "FAIL",
                          "perf", "flexref", "flexref_v2")

    def test_no_overwrite_of_evidence(self):
        old = self.root / "stats.json"
        old.write_text("historical evidence")
        with self.assertRaises(SystemExit):
            self.e.write(self.root, "stats", "PASS", [], {})
        self.assertEqual(old.read_text(), "historical evidence")
        self.assertFalse((self.root / "stats.md").exists())

    def gate_fixture(self, module, bad_bsa=False):
        # Run the generated shell job in an isolated checkout with fake workers,
        # and feed known tables through the real preflight and both gate CLIs.
        fixture = load(GA / "tests/test_takeover.py").Takeover()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        if bad_bsa:
            fixture.env["BAD_BSA"] = "yes"
        attempt = fixture.validation_fixture(module, before_parity=True)
        analysis = fixture.ga / "analysis"
        shutil.copy(GA / "analysis/evaluate.py", analysis)
        names = dict(zip(PAIRS, [f"pair{i:02d}" for i in range(16)]))
        peak = 45776 if module == "flexref" else 23000
        self.perf.assign(module=module, mem_peak_mib=peak).replace({"pair": names}).to_csv(
            fixture.root / "perf.csv", index=False)
        pairs = statistics(True).replace({"pair": names})
        if module == "flexref":
            pairs.metric = pairs.metric.str.replace("em_", "fr_", regex=False)
        pairs.to_csv(fixture.root / "pairs.csv", index=False)
        pd.read_csv(self.cpu).assign(module=module).replace({"run": names}).to_csv(
            analysis / "out/per_run_stage_seconds.csv", index=False)
        (analysis / "collect_metrics.py").write_text("""import shutil, sys
from pathlib import Path
root = Path(__file__).parents[2]
out = Path(sys.argv[sys.argv.index("--out")+1])
if sys.argv[1] == "models":
    out.write_text("synthetic")
elif not out.exists():
    shutil.copyfile(root / (sys.argv[1] + ".csv"), out)
""")
        fixture.fixture_manifest()
        return fixture, attempt, [sys.executable, "-IB", analysis / "evaluate.py", "--stage", module]

    def test_published_attempt_to_real_evaluator(self):
        fixture, dev, cli = self.gate_fixture("emref")
        (dev.parent / "eval/parity.json").write_text(json.dumps(
            dict(stage="emref", mode="parity", verdict="PASS")))
        self.assertIn("missing emref parity", fixture.ledger("can-submit", "emref", "validation", code=1))
        fixture.call(*cli, "parity", "--parity", dev / "parity.csv", "--out", dev.parent / "eval/try_001")
        attempt = fixture.submit_validation("emref")
        fixture.call("bash", attempt / "job.sbatch")
        fixture.ledger("reconcile")
        fixture.call("bash", fixture.scripts / "em_val_post.sh", attempt)
        out = fixture.ga / "runs/emref/eval/validation_001"
        perf = attempt / "perf_input.csv"
        pairs = attempt / "metrics/pairs_emref.csv"
        gate2 = [*cli, "perf", "--perf", perf, "--out"]
        gate3 = [*cli, "stats", "--pairs", pairs, "--out"]
        self.assertIn("execution success first", fixture.call(*gate2, out, code=1))
        self.assertFalse(out.exists())
        fixture.ledger("job-result", "321", "success")
        receipt = attempt / "validated_inputs.json"
        original_receipt = receipt.read_bytes()
        original_table = perf.read_bytes()
        perf.write_bytes(original_table + b"\n")
        altered = json.loads(original_receipt)
        altered["hashes"]["perf_input.csv"] = hashlib.sha256(perf.read_bytes()).hexdigest()
        receipt.write_text(json.dumps(altered))
        self.assertIn("changed validation receipt", fixture.call(*gate2, out, code=1))
        perf.write_bytes(original_table)
        receipt.write_bytes(original_receipt)
        self.assertIn("missing emref perf", fixture.call(*gate3, out, code=1))
        self.assertFalse(out.exists())
        fixture.call(*gate2, out)
        perf_report = out / "perf.json"
        original_perf = perf_report.read_bytes()
        for replacement in ({"verdict": "FAIL"}, {"verdict": "REVIEW"},
                            {"validation_inputs": {"job": "wrong"}}):
            perf_report.write_text(json.dumps({**json.loads(original_perf), **replacement}))
            self.assertIn("matching PASS", fixture.call(*gate3, out, code=1))
            self.assertFalse((out / "stats.json").exists())
            self.assertFalse((out / "stats.md").exists())
        perf_report.write_bytes(original_perf)
        fixture.call(*gate3, out)
        self.assertIn("| cpu_distance_k_sd_report_only |", (out / "stats.md").read_text())
        for gate in (gate2, gate3):
            self.assertIn("refusing to repeat", fixture.call(*gate, out, code=1))
            self.assertIn("reports must use", fixture.call(*gate, out / "again", code=1))
            self.assertFalse((out / "again").exists())
        for gate in ("perf", "stats"):
            self.assertEqual(json.loads((out / f"{gate}.json").read_text())["verdict"], "PASS")
        # Refusal must preserve the active stage and the original job budget.
        report = out / "stats.json"
        original = report.read_bytes()
        ledger = fixture.state / "ledger.json"
        before = ledger.read_bytes()
        for replacement in ({"verdict": "FAIL"}, {"verdict": "REVIEW"},
                            {"validation_inputs": {"job": "old"}}):
            report.write_text(json.dumps({**json.loads(original), **replacement}))
            self.assertIn("matching PASS", fixture.ledger("finish", "emref", "passed", code=1))
            self.assertEqual(ledger.read_bytes(), before)
        report.write_bytes(original)
        data = pairs.read_bytes()
        pairs.write_text("changed after publication")
        result = fixture.call(*cli, "stats", "--pairs", pairs, "--out", out / "stale", code=1)
        self.assertIn("no verdict issued", result)
        self.assertFalse((out / "stale").exists())
        fixture.ledger("finish", "emref", "passed", code=1)
        pairs.write_bytes(data)
        fixture.ledger("finish", "emref", "passed", "synthetic gates")
        self.assertEqual(json.loads(ledger.read_bytes())["stages"]["emref"]["status"], "passed")

    def parity_table(self):
        return pd.DataFrame(dict(pair=pair, model=i, term=term, cns=i, gpu=i)
                            for pair in ("dev_a", "dev_b") for i in range(1, 101)
                            for term in self.e.PARITY_TERMS["flexref"])

    def test_parity_device_requires_one_complete_row(self):
        worker = load(GA / "analysis/parity_attempt.py")
        row = "GPU-01234567-1234-1234-1234-0123456789ab, Fixture GPU, 555.12"
        worker.check_device(row)
        for invalid in ("", "dummy", row + "\n" + row, row.replace("Fixture GPU", "N/A"),
                        row.replace("555.12", "unknown"), row.replace("GPU-", "other-")):
            with self.assertRaises(ValueError):
                worker.check_device(invalid)

    def test_parity_absolute_bsa_and_defined_correlation(self):
        (self.root / "panels/dev_pairs.txt").write_text("dev_a\ndev_b\n")
        for mode in ("boundary", "over", "energy", "constant", "flat_gpu", "both"):
            frame = self.parity_table()
            term = "bsa" if mode in ("boundary", "over") else "score"
            rows = frame.term == term
            ref = 1000 + frame.loc[rows, "model"]
            frame.loc[rows, "cns"] = 1000 if mode in ("constant", "both") else ref
            frame.loc[rows, "gpu"] = 1000 if mode in ("flat_gpu", "both") else (
                ref + (5 if mode == "boundary" else 6))
            path = self.root / "parity.csv"
            frame.to_csv(path, index=False)
            out = Path(tempfile.mkdtemp(dir=self.root))
            args = ["evaluate", "parity", "--stage", "flexref",
                    "--parity", str(path), "--out", str(out)]
            with patch.object(sys, "argv", args), patch.object(self.e, "verify_attempt"), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                self.e.main()
            report = json.loads((out / "parity.json").read_bytes())
            row = next(r for r in report["rows"] if r["term"] == term)
            self.assertEqual(report["verdict"], "PASS" if mode in ("boundary", "energy") else "FAIL")
            if mode in ("constant", "flat_gpu", "both"):
                self.assertIsNone(row["pearson_r"])
            else:
                self.assertEqual(row["frac_within_tol"], float(mode != "over"))

    def test_read_model_rejects_ambiguous_measurements_and_pairing(self):
        path = self.root / "model_1.pdb"
        remark = "REMARK initial structure 1 - ../2_seletop/from-here.pdb\n"
        atom = "ATOM      1  CA  DUM A   1       1.000   2.000   3.000\n"
        path.write_text(remark + atom)
        rec, ca = self.c.read_model(path, expected="from-here.pdb")
        self.assertEqual(rec["start"], "from-here.pdb")
        self.assertEqual(ca["A"][1], (1., 2., 3.))
        template = self.root / "start.pdb.gz"
        template.write_bytes(gzip.compress(atom.encode()))
        path.write_text(remark + atom + "END\n")
        self.c.read_model(path, template=template)
        template.write_bytes(gzip.compress((atom + atom).encode()))
        with self.assertRaisesRegex(ValueError, "duplicate prepared"):
            self.c.read_model(path, template=template)
        for invalid in (atom, remark + remark, remark + atom * 2, remark + atom.replace("1.000", "  nan"),
                        remark + "REMARK HADDOCK score: 4\n" * 2, remark + "REMARK energies: nan, 4\n",
                        remark + "REMARK energies: 2, 4\nREMARK energies: 3, 4\n"):
            path.write_text(invalid)
            with self.assertRaises(ValueError):
                self.c.read_model(path, expected="from-here.pdb")

    def test_parity_rejects_substituted_pairs_and_term_specific_models(self):
        (self.root / "panels/dev_pairs.txt").write_text("dev_a\ndev_b\n")
        good = self.parity_table()
        swapped = good.copy()
        swapped.loc[0, "model"] = 101  # Each term still has 200 records.
        for frame in (swapped, good.replace("dev_b", "unregistered"),
                      good.replace("dev_b", PAIRS[0]), good.iloc[1:],
                      pd.concat([good, good.iloc[:1]]), good.assign(cns=np.inf)):
            path = self.root / "parity.csv"
            frame.to_csv(path, index=False)
            out = Path(tempfile.mkdtemp(dir=self.root))
            args = ["evaluate", "parity", "--stage", "flexref",
                    "--parity", str(path), "--out", str(out)]
            with patch.object(sys, "argv", args), patch.object(self.e, "verify_attempt"), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as result:
                self.e.main()
            self.assertEqual(result.exception.code, 1)
            self.assertEqual(json.loads((out / "parity.json").read_text())["verdict"], "FAIL")

    def test_no_handwritten_or_relabeled_pass_even_with_matching_development_input(self):
        fixture, dev, cli = self.gate_fixture("flexref", bad_bsa=True)
        path = fixture.state / "ledger.json"
        job = json.loads(path.read_bytes())["jobs"]["320"]
        out = dev.parent / "eval/try_001"
        out.mkdir(parents=True)
        report = out / "parity.json"
        fake = dict(stage="flexref", mode="parity", verdict="PASS",
                    development_input=job["development_input"])
        report.write_text(json.dumps(fake))
        submit = ("can-submit", "flexref_v2", "validation")
        self.assertIn("matching PASS", fixture.ledger(*submit, code=1))
        report.unlink()
        gate = (*cli, "parity", "--parity", dev / "parity.csv", "--out", out)
        fixture.call(*gate, code=1)
        failed = json.loads(report.read_bytes())
        self.assertEqual(failed["verdict"], "FAIL")
        failed["verdict"] = "PASS"
        report.write_text(json.dumps(failed))
        self.assertIn("matching PASS", fixture.ledger(*submit, code=1))
        report.unlink()
        (out / "parity.md").unlink()
        self.assertIn("refusing to repeat", fixture.call(*gate, code=1))
        self.assertFalse(report.exists())

    def test_flexref_revision_requires_its_own_three_gates(self):
        fixture, dev, cli = self.gate_fixture("flexref")
        ledger = fixture.state / "ledger.json"
        old = json.loads(ledger.read_bytes())
        prior = fixture.ga / "runs/flexref/eval"
        (prior / "parity.json").write_text('{"stage":"flexref","mode":"parity","verdict":"PASS"}')
        (prior / "stats.json").write_text('{"verdict":"FAIL"}')
        parity = dev / "parity.csv"
        out = dev.parent / "eval/try_001"
        gate1 = [*cli, "parity", "--parity", parity, "--out"]
        can_validate = ["can-submit", "flexref_v2", "validation"]
        self.assertIn("missing flexref parity", fixture.ledger(*can_validate, code=1))
        fixture.call(*gate1, prior, code=1)
        fixture.call(*gate1, out)
        fixture.call(*gate1, out, code=1)
        saved = parity.read_bytes()
        parity.write_bytes(saved + b"\n")
        self.assertIn("changed parity table", fixture.ledger(*can_validate, code=1))
        parity.write_bytes(saved)
        (fixture.root / "src/sample").write_text("dirty")
        self.assertIn("uncommitted", fixture.ledger(*can_validate, code=1))
        (fixture.root / "src/sample").write_text("before")
        self.assertIn("validation 2/3", fixture.ledger(*can_validate))
        attempt = fixture.submit_validation("flexref")
        self.assertTrue(attempt.name.startswith("validation_002_"))
        fixture.call("bash", attempt / "job.sbatch")
        fixture.ledger("reconcile")
        fixture.call("bash", fixture.scripts / "fr_val_post.sh", attempt)
        gate2 = [*cli, "perf", "--perf", attempt / "perf_input.csv", "--out"]
        gate3 = [*cli, "stats", "--pairs", attempt / "metrics/pairs_flexref.csv", "--out"]
        out = dev.parent / "eval/validation_002"
        self.assertIn("execution success first", fixture.call(*gate2, out, code=1))
        fixture.ledger("job-result", "321", "success")
        fixture.ledger(*can_validate, code=1)
        fixture.call(*gate2, prior, code=1)
        self.assertIn("missing flexref perf", fixture.call(*gate3, out, code=1))
        self.assertFalse(out.exists())
        fixture.call(*gate2, out)
        perf = json.loads((out / "perf.json").read_text())
        self.assertEqual(perf["memory_limit_mib"] * 2**20, 48_000_000_000)
        self.assertEqual(perf["validation_inputs"]["development_input"]["job"], "320")
        finish = ["finish", "flexref_v2", "passed"]
        fixture.ledger(*finish, code=1)
        fixture.call(*gate3, out)
        self.assertIn("refusing to repeat", fixture.call(*gate3, out, code=1))
        report = out / "stats.json"
        original = report.read_bytes()
        for change in (dict(verdict="FAIL"), dict(verdict="REVIEW"), dict(validation_inputs={})):
            report.write_text(json.dumps({**json.loads(original), **change}))
            before = ledger.read_bytes()
            self.assertIn("matching PASS", fixture.ledger(*finish, code=1))
            self.assertEqual(ledger.read_bytes(), before)
        report.write_bytes(original)
        fixture.ledger(*finish)
        after = json.loads(ledger.read_bytes())
        self.assertEqual(after["stages"]["flexref_v2"]["status"], "passed")
        self.assertEqual(after["stages"]["emref"]["status"], "paused")
        self.assertEqual(after["stages"]["flexref"], old["stages"]["flexref"])
        digest = hashlib.sha256((dev.parent / "eval/try_001/parity.json").read_bytes()).hexdigest()
        old["jobs"]["320"]["gate_reports"] = {"parity": digest}
        self.assertEqual({k: after["jobs"][k] for k in old["jobs"]}, old["jobs"])
        self.assertEqual((prior / "stats.json").read_text(), '{"verdict":"FAIL"}')

    def test_collector_requires_one_window_and_complete_device_samples(self):
        log = self.root / "log"
        window = ("[2026-01-01 08:00:00,000 INFO] Running [emref] module\n"
                  "[2026-01-01 08:00:04,000 INFO] Module [emref] finished\n")
        devices = self.root / "devices"
        devices.write_text("0")
        samples = self.root / "gpu_util.csv"
        rows = [f"2026/01/01 08:00:0{i}.500,0,UUID0,test,{70 + i},0,100,1000,20\n"
                for i in range(4)]
        out = self.root / "perf.csv"
        args = ["collect", "perf", "--module", "emref", "--pair", PAIRS[0],
                "--run-dir", str(self.root), "--job-dir", str(self.root), "--out", str(out)]
        with patch.object(sys, "argv", args), patch.object(sys, "path", sys.path.copy()):
            samples.write_text("".join(rows))
            for bad in (window * 2, window + window.splitlines()[1], window.splitlines()[0]):
                log.write_text(bad)
                with self.assertRaises(SystemExit):
                    self.c.main()
            log.write_text(window)
            for bad in (rows[:1], rows[:1] + rows[2:], rows + rows[:1],
                        rows + [rows[0].replace(",70,", ",99,")],
                        ["bad\n"] + rows, [rows[0].replace(",70,", ",nan,")] + rows[1:],
                        [rows[0].replace(",100,", ",inf,")] + rows[1:]):
                samples.write_text("".join(bad))
                with self.assertRaises(SystemExit):
                    self.c.main()
                self.assertFalse(out.exists())
            samples.write_text("".join(rows))
            devices.write_text("0,1")
            with self.assertRaises(SystemExit):
                self.c.main()
            devices.write_text("UUID0")
            self.c.main()
            self.assertEqual(pd.read_csv(out).util_median.tolist(), [71.5])
            with self.assertRaises(SystemExit):
                self.c.main()
            self.assertEqual(len(pd.read_csv(out)), 1)

    def test_collector_preserves_intersection_and_requires_paired_data(self):
        pair = PAIRS[0]
        root = self.root / "models"
        dest = root / pair
        dest.mkdir(parents=True)
        table = pd.DataFrame(dict(pair=pair, model=[f"m{i}" for i in range(400)],
                                  start=[f"s{i}" for i in range(400)],
                                  score=1, air=3, lrmsd_ref=0.3))
        table.assign(arm="cpu_orig").to_csv(dest / "cpu_orig.csv", index=False)
        table.assign(arm="cpu_reseed", lrmsd_orig_same_start=0.2).to_csv(
            dest / "cpu_reseed.csv", index=False)
        gpu = table.assign(arm="gpu", lrmsd_orig_same_start=0.15)
        gpu.loc[0, "start"] = "different"
        out = self.root / "metrics.csv"
        args = ["collect", "pairs", "--stage", "emref", "--metrics-dir", str(root), "--out", str(out)]
        with patch.object(sys, "argv", args):
            with self.assertRaises(SystemExit):
                self.c.main()
            for bad in (gpu.iloc[:1], gpu.iloc[1:], gpu.drop(columns="lrmsd_orig_same_start"),
                        gpu.assign(lrmsd_orig_same_start=np.nan),
                        gpu.assign(lrmsd_orig_same_start=np.inf), gpu.assign(score=np.nan),
                        gpu.assign(start="other"), gpu.assign(model="same"),
                        gpu.assign(start=[f"other{i}" for i in range(400)])):
                bad.to_csv(dest / "gpu.csv", index=False)
                with self.assertRaises(SystemExit):
                    self.c.main()
                self.assertFalse(out.exists())
            gpu.to_csv(dest / "gpu.csv", index=False)
            self.c.main()
        rows = pd.read_csv(out)
        self.assertEqual(set(rows.n_models), {399})
        paired = rows[rows.metric == "em_paired_lrmsd_median"]
        self.assertEqual(dict(zip(paired.arm, paired.value)), {"cpu_orig": 0, "cpu_reseed": 0.2, "gpu": 0.15})
        args[3] = "flexref"
        out = self.root / "flexref.csv"
        args[-1] = str(out)
        with patch.object(sys, "argv", args):
            for arm in ("gpu", "cpu_orig", "cpu_reseed"):
                path = dest / f"{arm}.csv"
                saved = path.read_bytes()
                pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
                with self.assertRaisesRegex(SystemExit, "400 models before intersection"):
                    self.c.main()
                path.write_bytes(saved)
            self.c.main()
        self.assertEqual(set(pd.read_csv(out).n_models), {399})


if __name__ == "__main__":
    unittest.main()
