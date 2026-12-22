"""Offline migration tests. All Git operations and state writes use a temporary repo."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

GA = Path(__file__).resolve().parents[1]


class Takeover(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "checkout"
        self.ga = self.root / "gpu_agent"
        self.state = self.ga / "state"
        self.state.mkdir(parents=True)
        for name in ("bin", "hooks", "codex", "claude"):
            shutil.copytree(GA / name, self.ga / name,
                            ignore=shutil.ignore_patterns("__pycache__"))
        for module, prefix in (("emref", "em"), ("flexref", "fr")):
            scripts = Path("runs") / module / "eval/scripts"
            (self.ga / scripts).mkdir(parents=True)
            for name in ("validation.sh", "val_post.sh", "attempt.py"):
                shutil.copy(GA / scripts / f"{prefix}_{name}", self.ga / scripts)
        (self.root / "AGENTS.md").write_text("fixture")
        for path in ("AGENT_BRIEF.md", "README.md", "STATS_PLAN.md", "PRIORITY.md",
                     "runs/stage0_baseline/eval/scripts/prep_arm.py",
                     "analysis/collect_metrics.py", "analysis/evaluate.py",
                     "analysis/stage_timing.py", "analysis/out/per_run_stage_seconds.csv",
                     "panels/dev_pairs.txt", "panels/pair_index.csv"):
            (self.ga / path).parent.mkdir(exist_ok=True, parents=True)
            (self.ga / path).write_text(f"fixture {path}\n")
        (self.ga / "panels/validation_pairs.txt").write_text("HELD_OUT\n")
        shutil.copy(GA / "analysis/validation_attempt.py", self.ga / "analysis")
        shutil.copy(GA / "analysis/flexref_revision.py", self.ga / "analysis")
        shutil.copy(GA / "analysis/model_identity.py", self.ga / "analysis")
        shutil.copy(GA / "analysis/parity_attempt.py", self.ga / "analysis")
        (self.root / "src").mkdir()
        (self.root / "src/sample").write_text("before")
        (self.root / "src/haddock").mkdir()
        (self.root / "src/haddock/fixture").write_text("tracked fixture")
        (self.ga / "config.env").write_text(
            f"AGENT_ROOT={self.root}\nGA=$AGENT_ROOT/gpu_agent\nAGENT_ENV=$GA/env\n"
            "GIT_BRANCH=gpu-dev\nGIT_REMOTE=origin\nSLURM_HOST=fake\nBASELINE_HOST=local\n"
            "TRY_PARTITIONS=mock\nTRY_MINUTES=30\nMAX_CONCURRENT_GPU_JOBS=2\n"
            "MAX_TRIES=12\nMAX_VALIDATIONS=3\nSTAGES=sample\nTOKEN_BUDGET_TOTAL=0\n"
            "FLEXREF_V2_TRIES=12\n"
        )
        (self.state / "ledger.json").write_text(
            '{"stages":{"sample":{"status":"active"}},"jobs":{}}'
        )
        (self.state / "token_usage.json").write_text('{"campaign_new_tokens":123}')
        for f in ("HANDOFF.md", "DECISIONS.md"):
            (self.state / f).write_text(f)
        for f in ("CLAUDE.md", "AI-POLICY.md"):
            (self.root / f).write_text("project rules fixture")
        self.env = dict(HOME=temp.name, PATH=f"{self.root}:{Path(sys.executable).parent}:/usr/bin:/bin",
                        GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="Test", GIT_COMMITTER_NAME="Test",
                        GIT_AUTHOR_EMAIL="test@example.org", GIT_COMMITTER_EMAIL="test@example.org",
                        CLAUDE_CODE_OAUTH_TOKEN="fake_value")
        self.fake("codex", """import json, os, sys
from pathlib import Path
args = sys.argv[1:]
assert "exec" in args and "--json" in args and "never" in args
assert not any("dangerous" in a for a in args)
assert 'default_permissions="h3gpu"' in args
assert "permissions.h3gpu.network.enabled=false" in args
assert "CLAUDE_CODE_OAUTH_TOKEN" not in os.environ
prompt = sys.stdin.read()
assert "project rules fixture" in prompt and "HANDOFF.md" in prompt
assert "fixture README.md" in prompt
assert "DECISIONS.md" in prompt and "fixture task" in prompt
Path("called").touch()
Path(args[args.index("--output-last-message")+1]).write_text("finished")
print(json.dumps({"type":"turn.completed","usage":{
    "input_tokens":11,"cached_input_tokens":3,"output_tokens":2}}))
""")
        for command in ("ssh", "mail", "claude", "sbatch"):
            self.fake(command, 'from pathlib import Path\nPath("unexpected").touch()\nraise SystemExit(9)')
        self.fixture_manifest()
        self.call("git", "init", "-q", "-b", "gpu-dev")
        self.call("git", "add", ".")
        self.call("git", "commit", "-qm", "fixture")
        self.call("git", "branch", "main")

    def fake(self, name, script):
        tool = self.root / name
        tool.write_text(f"#!{sys.executable}\n" + script)
        tool.chmod(0o700)

    def fixture_manifest(self):
        # Independent fixture hashes. Never invoke the human approval utility.
        paths = [self.root / "AGENTS.md", self.ga / "config.env", *self.ga.glob("*.md")]
        paths.extend((self.ga / "runs/emref/eval/scripts").glob("*"))
        paths.extend((self.ga / "runs/flexref/eval/scripts").glob("*"))
        paths.append(self.ga / "runs/stage0_baseline/eval/scripts/prep_arm.py")
        for d in ("bin", "hooks", "codex", "claude", "panels", "analysis"):
            paths.extend((self.ga / d).rglob("*"))
        files = {os.path.relpath(p, self.ga): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in paths if p.is_file()}
        for name in ("CLAUDE.md", "AI-POLICY.md"):
            files["main:" + name] = hashlib.sha256((self.root / name).read_bytes()).hexdigest()
        (self.state / "approvals.json").write_text(json.dumps({"manifest": files}))

    def call(self, *args, code=0, stdin=None, cwd=None):
        result = subprocess.run(args, cwd=cwd or self.root, env=self.env,
                                text=True, capture_output=True, input=stdin, timeout=30)
        self.assertEqual(result.returncode, code, result.stderr + result.stdout)
        self.assertFalse((self.root / "unexpected").exists())
        return result.stdout + result.stderr

    def driver(self, *args, code=0):
        return self.call("gpu_agent/bin/run_agent.sh", *args, code=code)

    def inventory(self, code=0):
        # The same inventory builder as the operator script, without a renewal.
        return self.call(sys.executable, "-IB", "gpu_agent/hooks/guard.py",
                         "--inventory", code=code)

    def ledger(self, *args, code=0):
        return self.call("gpu_agent/bin/ledger.py", *args, code=code)

    def seed_ledger(self, stages, jobs):
        config = self.ga / "config.env"
        config.write_text(config.read_text().replace(
            "STAGES=sample", 'STAGES="' + " ".join(stages) + '"'))
        self.fixture_manifest()
        (self.state / "ledger.json").write_text(json.dumps({"stages": stages, "jobs": jobs}))

    def test_cpu_fidelity_rule_reaches_supervised_session(self):
        for name in ("../AGENTS.md", "README.md", "AGENT_BRIEF.md", "codex/stage_prompt.md"):
            contents = (GA / name).read_text()
            self.assertIn("3105ef38", contents)
            self.assertIn("bit-for-bit", contents.lower())
            self.assertIn("operator approval", " ".join(contents.lower().split()))
            (self.ga / name).write_text(contents)
        self.fixture_manifest()
        self.fake("codex", """import json, sys
from pathlib import Path
prompt = sys.stdin.read()
for name in ("AGENTS.md", "gpu_agent/README.md", "gpu_agent/codex/stage_prompt.md"):
    assert Path(name).read_text() in prompt
Path(sys.argv[sys.argv.index("--output-last-message")+1]).write_text("checked")
print(json.dumps({"type":"turn.completed","usage":{
    "input_tokens":1,"cached_input_tokens":0,"output_tokens":1}}))
""")
        self.assertIn("checked", self.driver("--task", "fixture task"))

    def test_terminal_stages_cannot_be_rewritten(self):
        terminal = {"stage0_baseline": "passed", "rigidbody": "failed",
                    "flexref": "blocked", "other": "skipped"}
        stages = {s: dict(status=status, finished="earlier", note="original evidence")
                  for s, status in terminal.items()}
        stages["emref"] = {"status": "active"}
        jobs = {"42": dict(stage="flexref", kind="validation", result="success", n=1)}
        self.seed_ledger(stages, jobs)
        path = self.state / "ledger.json"
        before = path.read_bytes()
        for stage, status in terminal.items():
            with self.subTest(stage=stage):
                for target in terminal.values():
                    out = self.ledger("finish", stage, target, "accepted by user", code=1)
                    self.assertIn(f"{stage} is {status}", out)
                self.ledger("start", stage, code=1)
                self.ledger("can-submit", stage, "try", code=1)
                self.ledger("record-job", stage, "try", "99", "mock", code=1)
        self.ledger("reconcile")  # No scheduler contact for historical jobs.
        self.assertEqual(self.ledger("current").strip(), "emref")
        self.assertEqual(path.read_bytes(), before)

    def test_ordered_stage_transitions_and_job_results(self):
        stages = {"sample": {"status": "pending"}, "later": {"status": "pending"}}
        self.seed_ledger(stages, {})
        path = self.state / "ledger.json"
        self.ledger("start", "later", code=1)
        self.ledger("finish", "sample", "passed", code=1)
        self.ledger("can-submit", "sample", "try", code=1)
        self.ledger("record-job", "sample", "try", "17", "mock", code=1)
        self.ledger("start", "sample")
        self.ledger("start", "sample", code=1)
        self.ledger("start", "later", code=1)
        self.ledger("record-job", "sample", "validation", "17", "mock")
        before = path.read_bytes()
        self.ledger("finish", "sample", "passed", code=1)
        self.ledger("job-result", "17", "passed", code=1)
        self.ledger("record-job", "sample", "try", "17", "mock", code=1)
        self.assertEqual(path.read_bytes(), before)
        self.ledger("job-result", "17", "success", "unconfirmed", code=1)
        self.fake("ssh", 'print("17|COMPLETED|0:0|2026-01-01T08:00:00|00:01:00|node")')
        self.ledger("reconcile")
        self.ledger("job-result", "17", "success", "execution completed")
        before = path.read_bytes()
        self.assertEqual(json.loads(before)["stages"]["sample"]["status"], "active")
        self.ledger("job-result", "17", "fail", "replacement", code=1)
        self.assertEqual(path.read_bytes(), before)
        self.ledger("finish", "sample", "blocked", "awaiting review")
        self.ledger("start", "later")
        after = json.loads(path.read_bytes())
        self.assertEqual(after["jobs"], json.loads(before)["jobs"])
        self.assertEqual(after["stages"]["sample"]["status"], "blocked")
        self.assertEqual(after["stages"]["later"]["status"], "active")

    def test_preserve_spent_budgets_and_job_ids(self):
        jobs = {str(i): dict(stage="sample", kind="try" if i < 12 else "validation",
                             result="fail", acct_state="COMPLETED") for i in range(15)}
        self.seed_ledger({"sample": {"status": "active"}}, jobs)
        path = self.state / "ledger.json"
        before = path.read_bytes()
        for kind in ("try", "validation"):
            self.assertIn("budget exhausted", self.ledger("can-submit", "sample", kind, code=1))
            self.assertIn("budget exhausted", self.ledger(
                "record-job", "sample", kind, "new", "mock", code=1))
        self.ledger("job-result", "12", "success", code=1)
        self.ledger("record-job", "sample", "baseline", "new", "mock", code=1)
        self.assertIn("tries 12/12  validations 3/3", self.ledger("status"))
        self.assertEqual(path.read_bytes(), before)

    def test_reconcile_cannot_refund_recorded_work_or_rewrite_history(self):
        stages = {"previous": {"status": "failed"}, "sample": {"status": "active"}}
        jobs = {
            "10": dict(stage="previous", kind="try", result="fail"),
            "11": dict(stage="sample", kind="try", result="fail"),
            "12": dict(stage="sample", kind="try", result=None),
            "13": dict(stage="sample", kind="try", result=None),
        }
        self.seed_ledger(stages, jobs)
        self.fake("ssh", """import sys
assert " -j 11,12,13 " in sys.argv[-1]
print("10|CANCELLED|0:0|Unknown|00:00:00|node")
print("11|CANCELLED|0:0|Unknown|00:00:00|node")
print("12|NODE_FAIL|1:0|2026-01-01T08:00:00|00:01:00|node")
print("13|CANCELLED|0:0|Unknown|00:00:00|node")
""")
        self.ledger("reconcile")
        after = json.loads((self.state / "ledger.json").read_text())
        self.assertEqual(after["stages"], stages)
        self.assertEqual(after["jobs"]["10"], jobs["10"])
        self.assertEqual(after["jobs"]["11"]["result"], "fail")
        self.assertEqual([k for k, j in after["jobs"].items() if j.get("refunded")], ["13"])
        self.assertIn("try 3/12", self.ledger("can-submit", "sample", "try"))
        self.ledger("job-result", "13", "success", code=1)

    def test_stop_and_pending_approval_prevent_stage_changes(self):
        path = self.state / "ledger.json"
        before = path.read_bytes()
        (self.ga / "STOP").touch()
        for args in (("start", "sample"), ("finish", "sample", "passed"),
                     ("can-submit", "sample", "try")):
            self.assertIn("STOP", self.ledger(*args, code=2))
        (self.ga / "STOP").unlink()  # Disposable fixture only.
        (self.ga / "README.md").write_text("unapproved")
        self.assertIn("approval", self.ledger("finish", "sample", "passed", code=2))
        self.assertEqual(path.read_bytes(), before)

    def test_unknown_accounting_is_never_success(self):
        self.ledger("record-job", "sample", "try", "17", "mock")
        path = self.state / "ledger.json"
        before = path.read_bytes()
        good = "17|COMPLETED|0:0|2026-01-01T08:00:00|00:01:00|node"
        for output, rc in (("", 0), (good, 9), (good.replace("17|", "18|"), 0),
                           (good.replace("COMPLETED", "UNKNOWN"), 0),
                           (good.replace("2026-01-01T08:00:00", "Unknown"), 0),
                           (good.replace("0:0|", "|"), 0), (good + "\n" + good, 0)):
            with self.subTest(output=output, rc=rc):
                self.fake("ssh", f"""import sys
if sys.argv[-1].startswith("sacct "):
    print({output!r})
    sys.exit({rc})
""")
                self.assertIn("UNKNOWN", self.call("gpu_agent/bin/wait_job.sh", "17", "0", code=2))
                self.assertIn("UNKNOWN", self.ledger("reconcile", code=2))
                self.ledger("job-result", "17", "success", code=1)
                self.assertEqual(path.read_bytes(), before)
        self.fake("ssh", "raise SystemExit(5)")
        self.assertIn("UNKNOWN", self.call("gpu_agent/bin/wait_job.sh", "17", "0", code=2))
        self.assertIn("UNKNOWN", self.call("gpu_agent/bin/submit_job.sh", "sample", "try",
                                          "mock", "--", "true", code=2))
        self.assertFalse((self.ga / "runs/sample").exists())
        self.assertEqual(path.read_bytes(), before)
        self.fake("ssh", 'print("NEW_STATE")')
        self.assertIn("UNKNOWN", self.call("gpu_agent/bin/wait_job.sh", "17", "0", code=2))

    def test_accounting_exit_and_state_must_agree(self):
        self.ledger("record-job", "sample", "try", "17", "mock")
        for state, rc, expected in (("FAILED", "1:0", 1), ("COMPLETED", "0:9", 1),
                                    ("RUNNING", "0:0", 3), ("COMPLETED", "0:0", 0)):
            self.fake("ssh", f"""import sys
if sys.argv[-1].startswith("sacct "):
    print("17|{state}|{rc}|2026-01-01T08:00:00|00:01:00|node")
""")
            self.call("gpu_agent/bin/wait_job.sh", "17", "0", code=expected)
        self.fake("ssh", 'print("17|COMPLETED|1:0|2026-01-01T08:00:00|00:01:00|node")')
        self.ledger("reconcile")
        self.ledger("job-result", "17", "success", code=1)
        self.ledger("job-result", "17", "fail")

    def test_unresolved_job_cannot_be_finalized_or_refunded(self):
        self.ledger("record-job", "sample", "try", "17", "mock")
        path = self.state / "ledger.json"
        before = path.read_bytes()
        for state, rc in (("RUNNING", 3), ("UNKNOWN", 2), ("CANCELLED", 2),
                          ("BOOT_FAIL", 2), ("NODE_FAIL", 2)):
            self.fake("ssh", f'print("17|{state}|0:0|Unknown|01:00:00|node")')
            self.ledger("reconcile", code=rc)
            for result in ("success", "fail"):
                self.assertIn("terminal accounting", self.ledger("job-result", "17", result, code=1))
            self.ledger("finish", "sample", "failed", code=1)
            self.assertIn("reconcile outstanding", self.driver("--dry-run", code=2))
            self.assertEqual(path.read_bytes(), before)
        self.fake("ssh", 'print("17|FAILED|1:0|2026-01-01T08:00:00|01:00:00|node")')
        self.ledger("reconcile")
        self.ledger("job-result", "17", "fail")
        self.assertIn("try 2/12", self.ledger("can-submit", "sample", "try"))

    def test_missing_ledger_history_cannot_reset_budgets(self):
        path = self.state / "ledger.json"
        for data in ('{"stages":{},"jobs":{}}', '{"stages":{"sample":{"status":"pending"}}}',
                     '{"stages":{"sample":{"status":"unrecognized"}},"jobs":{}}', '{'):
            path.write_text(data)
            self.assertIn("operator review required", self.ledger("start", "sample", code=1))
            self.assertEqual(path.read_text(), data)
        path.unlink()
        self.assertIn("missing campaign ledger", self.ledger("start", "sample", code=1))
        self.assertFalse(path.exists())

    def test_paused(self):
        (self.ga / "STOP").touch()
        self.assertIn("STOP", self.driver("--task", "fixture task", code=2))
        self.assertIn("STOP", self.call("gpu_agent/bin/submit_job.sh", code=2))
        self.assertFalse((self.root / "called").exists())

    def test_manifest(self):
        path = self.ga / "codex/stage_prompt.md"
        path.write_text("tampered")
        self.assertIn("stage_prompt.md", self.driver("--task", "fixture task", code=2))
        self.fixture_manifest()
        (self.ga / "bin/unexpected").touch()
        self.assertIn("unexpected", self.driver("--dry-run", code=2))
        (self.state / "approvals.json").unlink()
        self.assertIn("approval", self.driver("--dry-run", code=2))
        self.assertFalse((self.root / "called").exists())

    def test_explicit_start_and_offline_preflight(self):
        self.driver(code=2)
        self.assertIn("Offline checks passed", self.driver("--dry-run"))
        self.assertFalse((self.root / "called").exists())
        self.assertEqual(self.call("git", "status", "--porcelain"), "")

    def test_inventory_cannot_shrink_on_renewal(self):
        approval = self.state / "approvals.json"
        before = approval.read_bytes()
        expected = json.loads(before)["manifest"]
        self.assertEqual(json.loads(self.inventory()), expected)
        for name in ("../AGENTS.md", "README.md", "STATS_PLAN.md", "analysis/evaluate.py",
                     "analysis/collect_metrics.py", "analysis/stage_timing.py",
                     "analysis/out/per_run_stage_seconds.csv", "panels/dev_pairs.txt",
                     "panels/validation_pairs.txt", "panels/pair_index.csv",
                     "runs/emref/eval/scripts/em_validation.sh", "runs/emref/eval/scripts/em_val_post.sh",
                     "runs/emref/eval/scripts/em_attempt.py",
                     "analysis/validation_attempt.py", "analysis/flexref_revision.py", "analysis/model_identity.py",
                     "analysis/parity_attempt.py",
                     "runs/flexref/eval/scripts/fr_attempt.py",
                     "runs/flexref/eval/scripts/fr_validation.sh", "runs/flexref/eval/scripts/fr_val_post.sh",
                     "runs/stage0_baseline/eval/scripts/prep_arm.py",
                     "bin/submit_job.sh", "bin/codex_driver.py", "codex/stage_prompt.md"):
            with self.subTest(name=name):
                path = self.ga / name
                saved = self.root / "removed"
                path.rename(saved)
                try:
                    self.assertIn(name, self.inventory(code=2))
                    self.assertEqual(approval.read_bytes(), before)
                finally:
                    saved.rename(path)

    def test_nested_file_and_symlink(self):
        approval = self.state / "approvals.json"
        before = approval.read_bytes()
        directory = self.ga / "codex/nested"
        directory.mkdir()
        extra = directory / "instructions.md"
        extra.touch()
        self.assertIn("unexpected protected file", self.inventory(code=2))
        self.assertIn("nested/instructions.md", self.driver("--dry-run", code=2))
        extra.unlink()
        extra.symlink_to(self.root / "absent")
        self.assertIn("symlink", self.driver("--dry-run", code=2))
        self.assertEqual(approval.read_bytes(), before)

    def test_operating_instructions_are_frozen(self):
        for path in (self.ga / "README.md", self.root / "AGENTS.md",
                     self.ga / "codex/stage_prompt.md", self.ga / "AGENT_BRIEF.md"):
            before = path.read_bytes()
            path.write_text("changed")
            self.assertIn(path.name, self.driver("--task", "fixture task", code=2))
            path.write_bytes(before)
        # Advance the fixture's main ref without touching the checkout or index.
        blob = self.call("git", "hash-object", "-w", "--stdin", stdin="new policy").strip()
        tree = self.call("git", "mktree", stdin=(
            f"100644 blob {blob}\tAI-POLICY.md\n100644 blob {blob}\tCLAUDE.md\n")).strip()
        commit = self.call("git", "commit-tree", tree, "-p", "main", "-m", "fixture").strip()
        self.call("git", "update-ref", "refs/heads/main", commit)
        output = self.driver("--task", "fixture task", code=2)
        self.assertIn("main:AI-POLICY.md", output)
        self.assertIn("main:CLAUDE.md", output)
        self.assertFalse((self.root / "called").exists())

    def test_job_argv_round_trip(self):
        self.fake("ssh", """import sys
if sys.argv[-1].startswith("sbatch --parsable "):
    print(321)
elif not sys.argv[-1].startswith("squeue "):
    raise SystemExit(8)
""")
        script = self.root / "echo args.py"
        script.write_text("import json,sys; print(json.dumps(sys.argv[1:]))")
        args = ["PAIR_A PAIR_B", "8", "", "quote'\"", "a\nb", "*", "$HOME",
                "; touch unexpected", "$(touch unexpected)", "--", "a\\b"]
        self.call("gpu_agent/bin/submit_job.sh", "sample", "try", "mock", "--",
                  sys.executable, script.name, *args)
        command, = (self.ga / "runs/sample").glob("*/cmd.sh")
        self.assertEqual(json.loads(self.call("bash", command)), args)
        job = json.loads((self.state / "ledger.json").read_text())["jobs"]["321"]
        self.assertEqual(job["run_dir"], str(command.parent))
        self.assertEqual(shlex.split(job["desc"])[:4],
                         [sys.executable, script.name, "PAIR_A PAIR_B", "8"])

    def revision_history(self):
        stages = {"rigidbody": dict(status="failed"), "flexref": dict(status="blocked", note="Gate 3"),
                  "emref": dict(status="active", started="earlier"), "integration": dict(status="pending")}
        jobs = {str(i): dict(stage="flexref", kind="try", n=i, result="success", acct_state="COMPLETED")
                for i in range(1, 11)}
        jobs["11"] = dict(stage="flexref", kind="validation", n=1, result="success",
                          acct_state="COMPLETED", acct_exit="0:0")
        jobs["12"] = dict(stage="emref", kind="validation", n=1, result="fail", acct_state="COMPLETED")
        self.seed_ledger(stages, jobs)
        return stages, jobs

    def test_revision_start_and_resume_keep_terminal_records_and_history(self):
        stages, jobs = self.revision_history()
        path = self.state / "ledger.json"
        before = path.read_bytes()
        start = ["start-revision", "flexref_v2"]
        self.ledger("start", "flexref_v2", code=1)
        self.ledger("start-revision", "rigidbody", code=1)
        (self.ga / "STOP").touch()
        self.assertIn("STOP", self.ledger(*start, code=2))
        (self.ga / "STOP").unlink()  # Dummy checkout only.
        (self.ga / "README.md").write_text("unapproved")
        self.assertIn("approval", self.ledger(*start, code=2))
        self.fixture_manifest()
        self.assertEqual(before, path.read_bytes())
        d = json.loads(before)
        d["jobs"]["12"]["result"] = None
        path.write_text(json.dumps(d))
        self.assertIn("outstanding", self.ledger(*start, code=1))
        del d["jobs"]["11"]
        path.write_text(json.dumps(d))
        self.assertIn("predecessor budget", self.ledger(*start, code=1))
        path.write_bytes(before)
        self.ledger(*start)
        self.assertEqual(self.ledger("current").strip(), "flexref_v2")
        self.assertIn("try 1/12", self.ledger("can-submit", "flexref_v2", "try"))
        self.ledger("resume", "emref", code=1)
        self.ledger("can-submit", "emref", "try", code=1)
        self.ledger("finish", "emref", "failed", code=1)
        self.ledger("finish", "flexref", "passed", code=1)
        self.ledger("finish", "flexref_v2", "passed", code=1)
        self.ledger("finish", "flexref_v2", "blocked")
        self.ledger("start", "integration", code=1)
        self.ledger("can-submit", "emref", "try", code=1)
        self.ledger("resume", "emref")
        self.ledger(*start, code=1)
        self.ledger("finish", "flexref_v2", "passed", code=1)
        after = json.loads(path.read_bytes())
        self.assertEqual(after["jobs"], jobs)
        self.assertEqual(after["stages"].pop("flexref_v2")["status"], "blocked")
        self.assertEqual(after["stages"], stages)

    def test_revision_budgets_no_rollover_or_validation_reset(self):
        self.revision_history()
        self.ledger("start-revision", "flexref_v2")
        path = self.state / "ledger.json"
        d = json.loads(path.read_bytes())
        for i in range(1, 12):
            d["jobs"][str(100+i)] = dict(stage="flexref_v2", kind="try", n=i,
                                         result="fail", acct_state="FAILED")
        path.write_text(json.dumps(d))
        self.assertIn("try 12/12", self.ledger("can-submit", "flexref_v2", "try"))
        self.ledger("record-job", "flexref_v2", "try", "112", "mock")
        d = json.loads(path.read_bytes())
        self.assertEqual(d["jobs"]["112"]["n"], 12)
        self.assertIn("exhausted", self.ledger("can-submit", "flexref_v2", "try", code=1))
        self.ledger("record-job", "flexref_v2", "try", "113", "mock", code=1)
        d["jobs"]["112"].update(result="fail", acct_state="FAILED")
        path.write_text(json.dumps(d))
        for i in (2, 3):
            self.ledger("record-job", "flexref_v2", "validation", str(200+i), "mock")
            d = json.loads(path.read_bytes())
            job = d["jobs"][str(200+i)]
            self.assertEqual(job["n"], i)
            job.update(result="fail", acct_state="FAILED")
            path.write_text(json.dumps(d))
        self.assertIn("3/3", self.ledger("can-submit", "flexref_v2", "validation", code=1))
        self.ledger("record-job", "flexref_v2", "validation", "204", "mock", code=1)
        del d["stages"]["flexref_v2"]
        path.write_text(json.dumps(d))
        self.assertIn("missing flexref revision", self.ledger("start-revision", "flexref_v2", code=1))

    def test_revision_submission_refuses_bypass_and_overlapping_requests(self):
        self.revision_history()
        self.ledger("start-revision", "flexref_v2")
        before = (self.state / "ledger.json").read_bytes()
        submit = ["gpu_agent/bin/submit_job.sh", "flexref_v2"]
        worker = self.ga / "runs/flexref/eval/scripts/fr_validation.sh"
        self.assertIn("held-out", self.call(*submit, "try", "mock", "--", "bash", worker, code=2))
        self.assertIn("requires a GPU", self.call(*submit, "validation", "mock", "--", "true", code=2))
        with (self.state / "submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertIn("in progress", self.call(*submit, "try", "mock", "--", "true", code=2))
        self.assertEqual((self.state / "ledger.json").read_bytes(), before)
        self.assertFalse((self.ga / "runs/flexref_v2").exists())

    def validation_fixture(self, module="emref", before_parity=False, command="parity", finalize=True):
        # Both the scheduler and scientific programs are dummy executables.
        self.scripts = self.ga / "runs" / module / "eval/scripts"
        self.env["FAKE_MODULE"] = module
        pairs = [f"pair{i:02d}" for i in range(16)]
        (self.ga / "panels/validation_pairs.txt").write_text("\n".join(pairs))
        (self.ga / "panels/pair_index.csv").write_text(
            f"pair,cpu_{module}_s,haddock_run,ref_model\n" +
            "".join(f"{p},10,dummy,dummy\n" for p in pairs))
        for pair in pairs:
            base = self.ga / "runs/stage0_baseline/eval/metrics" / module / pair
            base.mkdir(parents=True)
            for arm in ("cpu_orig", "cpu_reseed"):
                (base / f"{arm}.csv").write_text("dummy")
        (self.ga / "panels/dev_pairs.txt").write_text("dev_a\ndev_b\n")
        with (self.ga / "config.env").open("a") as f:
            f.write("VALIDATION_PARTITIONS=mock\nVALIDATION_HOURS=1\n")
        self.fake("ssh", """import sys
query = sys.argv[-1]
if query.startswith("sbatch --parsable "):
    print(320 if "/try_" in query else 321)
elif query.startswith("sacct "):
    jid = query.split("-j ")[1].split()[0]
    print(jid + "|COMPLETED|0:0|2026-01-01T08:00:00|00:01:00|node")
elif not query.startswith("squeue "):
    raise SystemExit(9)
""")
        self.fake("nvidia-smi", "print('GPU-01234567-1234-1234-1234-0123456789ab, Fixture GPU, 555.12')")
        self.fake("python", r"""import json, os, sys
from pathlib import Path
count = int(os.getenv("FAKE_MODELS", "400"))
module = os.environ["FAKE_MODULE"]
if sys.argv[1] == "-W":
    assert sys.argv[sys.argv.index("--offset")+1] == "0"
    if module == "flexref":
        assert sys.argv[sys.argv.index("--arm")+1] == "flexref_short"
        assert sys.argv[sys.argv.index("--nmodels")+1] == "400"
    run = Path(sys.argv[sys.argv.index("--out")+1])
    (run / "02_seletop").mkdir(parents=True)
    (run / "02_seletop/io.json").write_text(json.dumps(
        {"output": [{"py/id": i} for i in range(count)]}))
    (run.parent / "seeds_in.tsv").write_text("model\tseed\n" + "".join(
        f"start_{i}.pdb\t{i}\n" for i in range(count)))
    (run.parent / "arm.cfg").write_text(f"[{module}]\ndebug = true\n")
elif sys.argv[1] == "-c":
    if module == "flexref":
        assert Path("arm.cfg").read_text() == "[flexref]\ngpu = true\n"
    pair = Path.cwd().name
    if pair in os.getenv("SIMULATE_FAILURE", "").split(","):
        raise SystemExit(17)
    Path("run/02_seletop").rename("run/2_seletop")
    step = Path(f"run/3_{module}")
    step.mkdir()
    models = [dict(file_name=f"dummy_{i}.pdb", ori_name=f"start_{i}.pdb", seed=i)
              for i in range(count)]
    if pair == os.getenv("BAD_SEED"):
        models[0].pop("seed")
    (step / "io.json").write_text(json.dumps({"output": models}))
    Path("run/log").write_text("no device" if pair == os.getenv("NO_GPU_LOG") else "[gpu] dummy output")
    body = ("ATOM      1  CA  DUM A   1       0.000   0.000   0.000\n"
            "ATOM      2  CA  DUM A   2       0.000   0.000   1.000\n"
            "ATOM      3  CA  DUM A   3       0.000   1.000   0.000\n"
            "ATOM      4  CA  DUM B   1       1.000   1.000   1.000\n"
            "ATOM      5  CA  DUM B   2       1.000   2.000   1.000\nEND\n")
    previous = Path("run/1_rigidbody" if module == "flexref" else "run/01_flexref")
    previous.mkdir()
    (previous / "template").write_text(body)
    body = "REMARK HADDOCK score: 3\nREMARK energies: 0,0,0,0,0,0,0,4\n" + body
    for i, model in enumerate(models):
        os.link(previous / "template", previous / model["ori_name"])
        if i or pair != os.getenv("MISSING_OUTPUT"):
            remark = f"REMARK initial structure 1 - ../2_seletop/{model['ori_name']}\n"
            (step / model["file_name"]).write_text(
                remark if i == 0 and pair == os.getenv("TRUNCATED") else remark + body)
else:
    raise SystemExit(9)
""")
        (self.ga / "analysis/collect_metrics.py").write_text("""import os, sys
from pathlib import Path
if os.getenv("COLLECT_FAIL") == sys.argv[1]:
    raise SystemExit(19)
out = Path(sys.argv[sys.argv.index("--out")+1])
with out.open("a") as f:
    print(sys.argv[1], file=f)
""")
        (self.ga / "analysis/evaluate.py").write_text("""import sys
from pathlib import Path
assert sys.argv[1] == "check-inputs"
assert Path(sys.argv[sys.argv.index("--perf")+1]).read_text().splitlines() == ["perf"] * 16
assert Path(sys.argv[sys.argv.index("--pairs")+1]).read_text().strip() == "pairs"
""")
        # Only a synthetic harness is present in this fixture's committed
        # source snapshot. It cannot import the production package.
        src = self.root / "src/haddock"
        (src / "__init__.py").touch()
        gpu = src / f"modules/refinement/{module}/gpu"
        gpu.mkdir(parents=True)
        (gpu / "parity.py").write_text(r"""import csv, os
from pathlib import Path

def main(argv):
    def arg(name):
        return argv[argv.index(name) + 1]
    pair = arg("--pair")
    module = os.environ["FAKE_MODULE"]
    root = Path(arg("--work"))
    models = range(1, 101)
    if argv[0] == "ref":
        (root / "models.txt").write_text(" ".join(map(str, models)))
        inp = root / "inputs"
        inp.mkdir()
        for i in models:
            for name in (f"in_{i}.pdb", f"{module}_{i}.inp", f"{module}_{i}.pdb"):
                (inp / name).write_text(f"{pair} {i}")
    else:
        assert argv[0] == "gpu" and arg("--device") == "cuda:0"
        with open(arg("--out"), "x") as f:
            writer = csv.writer(f)
            writer.writerow(["pair", "model", "term", "cns", "gpu"])
            for i in models:
                for term in "bonds angles improper dihe vdw elec air desolv bsa score".split():
                    ref = 1000 + i if term == "bsa" else i
                    delta = 6 if term == "bsa" and os.getenv("BAD_BSA") else 0
                    writer.writerow([pair, i, term, ref, ref + delta])
    return 0
""")
        self.call("git", "add", "src")
        self.call("git", "commit", "-qm", "dummy harness")
        self.env.update(CUDA_VISIBLE_DEVICES="0", SLURM_JOB_ID="320", SLURM_CPUS_PER_TASK="1")
        stage = "flexref_v2" if module == "flexref" else "emref"
        if module == "flexref":
            self.revision_history()
            self.ledger("start-revision", "flexref_v2")
        else:
            self.seed_ledger({"emref": {"status": "active"}}, {})
        self.call("gpu_agent/bin/submit_job.sh", stage, "try", "mock", "--", command)
        dev, = (self.ga / "runs" / stage).glob("try_*")
        self.call("bash", dev / "job.sbatch")
        self.env.update(CUDA_VISIBLE_DEVICES="0,1,2,3", SLURM_JOB_ID="321")
        self.ledger("reconcile")
        if not finalize:
            return dev
        self.ledger("job-result", "320", "success")
        if before_parity:
            return dev
        out = dev.parent / "eval/try_001"
        out.mkdir(parents=True)
        ledger = self.state / "ledger.json"
        data = json.loads(ledger.read_bytes())
        job = data["jobs"]["320"]
        (out / "parity.json").write_text(json.dumps(dict(
            stage=module, mode="parity", verdict="PASS", development_input=job["development_input"])))
        # Stub both sides of evaluator publication in the controller-only
        # fixtures. test_validation exercises publication by the real CLI.
        job["gate_reports"] = {"parity": hashlib.sha256((out / "parity.json").read_bytes()).hexdigest()}
        ledger.write_text(json.dumps(data))
        return self.submit_validation(module)

    def submit_validation(self, module):
        stage = "flexref_v2" if module == "flexref" else "emref"
        worker = "fr_validation.sh" if module == "flexref" else "em_validation.sh"
        self.call("gpu_agent/bin/submit_job.sh", stage, "validation", "mock",
                  "--gpus", "4", "--", "bash", self.scripts / worker)
        attempt, = (self.ga / "runs" / stage).glob("validation_*")
        return attempt

    def test_late_parity_after_noop_cannot_become_development_evidence(self):
        dev = self.validation_fixture("flexref", before_parity=True, command="true")
        self.assertFalse((dev / "parity.csv").exists())
        (dev / "parity.csv").write_text("pair,model,term,cns,gpu\ndev_a,1,bsa,5,5\n")
        (dev / "parity_complete.json").write_text("{}")
        before = (self.state / "ledger.json").read_bytes()
        self.assertIn("registered parity allocation",
                      self.ledger("can-submit", "flexref_v2", "validation", code=1))
        self.assertEqual(before, (self.state / "ledger.json").read_bytes())

    def test_completion_verification_precedes_job_success(self):
        dev = self.validation_fixture("flexref", finalize=False)
        ledger = self.state / "ledger.json"
        before = ledger.read_bytes()
        for name in ("parity.csv", "devices", "parity_complete.json", "meta.txt", "calculation/device.txt",
                     "calculation/dev_a/inputs/in_1.pdb", "calculation/dev_b/terms.csv"):
            path = dev / name
            data = path.read_bytes()
            path.write_bytes(data + b"unexpected")
            with self.subTest(name=name):
                self.assertIn("unverified parity", self.ledger("job-result", "320", "success", code=1))
                self.assertEqual(ledger.read_bytes(), before)
            path.write_bytes(data)
        self.ledger("job-result", "320", "success")
        job = json.loads(ledger.read_bytes())["jobs"]["320"]
        self.assertEqual(job["development_input"]["sha256"],
                         hashlib.sha256((dev / "parity.csv").read_bytes()).hexdigest())
        self.assertNotIn("validation", [j["kind"] for j in json.loads(ledger.read_bytes())["jobs"].values()
                                        if j["stage"] == "flexref_v2"])

    def test_emref_requires_current_parity_at_submission_and_plan(self):
        root = self.validation_fixture()
        dev, = root.parent.glob("try_*")
        original = (dev / "parity_complete.json").read_bytes()
        (dev / "parity_complete.json").write_bytes(original + b" ")
        self.assertIn("receipt", self.call("bash", root / "job.sbatch", code=1))
        self.assertFalse((root / "attempt.json").exists())
        (dev / "parity_complete.json").write_bytes(original)
        (self.root / "src/sample").write_text("unreviewed")
        self.assertIn("uncommitted", self.call("bash", root / "job.sbatch", code=1))
        self.assertFalse((root / "attempt.json").exists())

    def test_flexref_worker_failure_cannot_be_hidden_by_scheduler(self):
        root = self.validation_fixture("flexref")
        self.env["SIMULATE_FAILURE"] = "pair00"
        self.call("bash", root / "job.sbatch", code=1)
        self.assertIn("rc 17", (root / "pair00/times.txt").read_text())
        self.assertFalse((root / "complete.json").exists())
        self.ledger("reconcile")
        self.ledger("job-result", "321", "success", code=1)
        self.call("bash", self.scripts / "fr_val_post.sh", root, code=1)
        self.assertFalse((root / "metrics").exists())
        self.ledger("job-result", "321", "fail")
        self.assertIn("validation 3/3", self.ledger("can-submit", "flexref_v2", "validation"))
        self.ledger("can-submit", "flexref_v2", "try", code=1)

    def test_flexref_missing_output_fails_even_with_zero_exit(self):
        root = self.validation_fixture("flexref")
        self.env["MISSING_OUTPUT"] = "pair06"
        self.assertIn("incomplete or ambiguous", self.call("bash", root / "job.sbatch", code=1))
        self.assertFalse((root / "complete.json").exists())

    def test_flexref_preparation_provenance_and_collection(self):
        root = self.validation_fixture("flexref")
        self.call("bash", root / "job.sbatch")
        post = self.scripts / "fr_val_post.sh"
        self.assertIn("unconfirmed", self.call("bash", post, root, code=1))
        self.ledger("reconcile")
        seeds = root / "pair00/seeds_in.tsv"
        original = seeds.read_bytes()
        seeds.write_bytes(original.replace(b"pdb\t0\n", b"pdb\t99\n"))
        self.assertIn("seed mismatch", self.call("bash", post, root, code=1))
        seeds.write_bytes(original)
        self.env["COLLECT_FAIL"] = "models"
        self.call("bash", post, root, code=1)
        for name in ("metrics", "perf_input.csv", "validated_inputs.json"):
            self.assertFalse((root / name).exists())

    def test_flexref_post_requires_fresh_outputs_and_matching_attempt(self):
        root = self.validation_fixture("flexref")
        self.call("bash", root / "job.sbatch")
        self.ledger("reconcile")
        post = self.scripts / "fr_val_post.sh"
        self.assertIn("validation directory", self.call(
            "bash", self.ga / "runs/emref/eval/scripts/em_val_post.sh", root, code=1))
        output = root / "pair03/run/3_flexref/dummy_7.pdb"
        os.utime(output, (1, 1))
        self.assertIn("stale output", self.call("bash", post, root, code=1))
        output.touch()
        self.call("bash", post, root)
        self.assertTrue((root / "metrics/pairs_flexref.csv").is_file())
        verify = [sys.executable, "-IB", self.scripts / "fr_attempt.py", "verify", root]
        self.assertEqual(json.loads(self.call(*verify))["revision"], "flexref_v2")
        (root / "metrics/pairs_flexref.csv").write_text("altered")
        self.assertIn("changed validation input", self.call(*verify, code=1))
        self.ledger("job-result", "321", "success", code=1)

    def test_swapped_output_remarks_cannot_pass_as_unique_origins(self):
        root = self.validation_fixture("flexref")
        self.call("bash", root / "job.sbatch")
        step = root / "pair00/run/3_flexref"
        a, b = step / "dummy_0.pdb", step / "dummy_1.pdb"
        first, second = a.read_bytes(), b.read_bytes()
        a.write_bytes(second)
        b.write_bytes(first)
        verify = [sys.executable, "-IB", self.scripts / "fr_attempt.py", "verify", root]
        self.assertIn("initial structure does not match", self.call(*verify, code=1))
        a.write_bytes(first.splitlines(keepends=True)[0] + first)
        b.write_bytes(second)
        self.assertIn("ambiguous initial structure", self.call(*verify, code=1))
        for truncated in (first.split(b"ATOM      5")[0], first.split(b"ATOM      5")[0] + b"END\n",
                          first.removesuffix(b"END\n")):
            a.write_bytes(truncated)
            self.assertIn("coordinate inventory", self.call(*verify, code=1))

    def test_worker_failures_reach_batch_exit(self):
        root = self.validation_fixture()
        self.env["SIMULATE_FAILURE"] = "pair12,pair13,pair14,pair15"
        self.call("bash", root / "job.sbatch", code=1)
        self.assertEqual(len(list(root.glob("pair*/times.txt"))), 16)
        self.assertEqual(sum("rc 17" in f.read_text() for f in root.glob("pair*/times.txt")), 4)
        self.assertIn("rc 1", (root / "meta.txt").read_text())
        self.assertFalse((root / "complete.json").exists())
        self.ledger("reconcile")  # Even erroneous scheduler success cannot override this.
        self.ledger("job-result", "321", "success", code=1)
        self.call("bash", self.scripts / "em_val_post.sh", root, code=1)
        self.assertFalse((root / "perf_input.csv").exists())
        self.ledger("job-result", "321", "fail", "worker failure")
        self.assertIn("did not succeed", self.ledger("finish", "emref", "passed", code=1))

    def test_single_early_failure_is_not_masked(self):
        root = self.validation_fixture()
        self.env["SIMULATE_FAILURE"] = "pair00"
        self.call("bash", root / "job.sbatch", code=1)
        self.assertFalse((root / "complete.json").exists())

    def test_missing_model_even_with_zero_worker_exit(self):
        root = self.validation_fixture()
        self.env["MISSING_OUTPUT"] = "pair00"
        output = self.call("bash", root / "job.sbatch", code=1)
        self.assertIn("incomplete or ambiguous", output)
        self.assertFalse((root / "complete.json").exists())

    def test_complete_validation_and_input_provenance(self):
        root = self.validation_fixture()
        self.call("bash", root / "job.sbatch")
        self.assertTrue((root / "complete.json").exists())
        post = self.scripts / "em_val_post.sh"
        self.assertIn("unconfirmed", self.call("bash", post, root, code=1))
        self.ledger("reconcile")
        self.call("bash", post, root)
        self.assertTrue((root / "validated_inputs.json").exists())
        self.ledger("job-result", "321", "success", "complete")
        self.assertIn("missing emref perf", self.ledger("finish", "emref", "passed", code=1))
        self.assertIn("refusing existing", self.call("bash", post, root, code=1))
        perf = root / "perf_input.csv"
        perf.write_text("other attempt")
        result = self.call(sys.executable, "-IB", self.scripts / "em_attempt.py",
                           "verify", root, code=1)
        self.assertIn("changed validation input", result)

    def test_matching_truncated_preparation_and_output_cannot_complete(self):
        root = self.validation_fixture()
        self.env["FAKE_MODELS"] = "1"
        self.assertIn("prepared inputs", self.call("bash", root / "job.sbatch", code=1))
        self.assertFalse((root / "complete.json").exists())

    def test_remark_only_model_fails_inside_allocation(self):
        root = self.validation_fixture()
        self.env["TRUNCATED"] = "pair00"
        self.assertIn("incomplete measurements", self.call("bash", root / "job.sbatch", code=1))
        self.assertFalse((root / "complete.json").exists())

    def test_emref_requires_gpu_log_and_seed(self):
        root = self.validation_fixture()
        self.env["BAD_SEED"] = "pair00"
        self.env["NO_GPU_LOG"] = "pair00"
        self.assertIn("missing GPU", self.call("bash", root / "job.sbatch", code=1))
        (root / "pair00/run/log").write_text("[gpu] dummy")
        verify = [sys.executable, "-IB", self.scripts / "em_attempt.py", "finish", root]
        self.assertIn("seed mismatch", self.call(*verify, code=1))
        model = root / "pair00/run/3_emref/io.json"
        data = json.loads(model.read_text())
        data["output"][0]["seed"] = 100
        model.write_text(json.dumps(data))
        self.assertIn("seed mismatch", self.call(*verify, code=1))
        self.assertFalse((root / "complete.json").exists())

    def test_renumbering_and_unique_prepared_and_output_identities(self):
        root = self.validation_fixture()
        # Either zero padding is valid, but two selections are ambiguous.
        self.call("bash", root / "job.sbatch")
        run = root / "pair00/run"
        (run / "2_seletop").rename(run / "02_seletop")
        verify = [sys.executable, "-IB", self.scripts / "em_attempt.py", "verify", root]
        self.assertIn("unconfirmed", self.call(*verify, code=1))
        (run / "2_seletop").mkdir()
        self.assertIn("ambiguous seletop", self.call(*verify, code=1))
        (run / "2_seletop").rmdir()
        seeds = run.parent / "seeds_in.tsv"
        original = seeds.read_text()
        seeds.write_text(original.replace("start_0.pdb", "start_1.pdb"))
        self.assertIn("duplicate prepared", self.call(*verify, code=1))
        seeds.write_text(original)
        models = run / "3_emref/io.json"
        models.write_text(models.read_text().replace("start_0.pdb", "start_1.pdb"))
        self.assertIn("ambiguous model output", self.call(*verify, code=1))

    def test_collector_failure_cannot_publish_or_reuse_tables(self):
        root = self.validation_fixture()
        self.call("bash", root / "job.sbatch")
        self.ledger("reconcile")
        self.env["COLLECT_FAIL"] = "models"
        self.call("bash", self.scripts / "em_val_post.sh", root, code=1)
        self.assertFalse((root / "validated_inputs.json").exists())
        self.assertFalse((root / "perf_input.csv").exists())
        self.assertFalse((root / "metrics").exists())
        self.ledger("job-result", "321", "success", code=1)

    def test_attempt_rejects_stale_files(self):
        root = self.validation_fixture()
        stale = root / "perf_input.csv"
        stale.write_text("prior evidence")
        self.assertIn("stale attempt", self.call("bash", root / "cmd.sh", code=1))
        self.assertEqual(stale.read_text(), "prior evidence")
        self.assertFalse((root / "attempt.json").exists())

    def test_attempt_rejects_superseded_or_mismatched_job(self):
        root = self.validation_fixture()
        self.call("bash", root / "job.sbatch")
        self.ledger("reconcile")
        post = self.scripts / "em_val_post.sh"
        (root / "jobid").write_text("322")
        self.assertIn("job ID mismatch", self.call("bash", post, root, code=1))
        (root / "jobid").write_text("321")
        self.ledger("record-job", "emref", "validation", "322", "mock", code=1)
        self.ledger("job-result", "321", "fail")
        self.ledger("record-job", "emref", "validation", "322", "mock")
        self.assertIn("superseded", self.call("bash", post, root, code=1))
        self.assertFalse((root / ".collecting").exists())

    def test_held_out_arguments_and_filenames_with_spaces(self):
        script = self.root / "script with spaces"
        script.write_text("HELD_OUT\n")
        for argument in (script.name, "dev HELD_OUT"):
            result = self.call("gpu_agent/bin/submit_job.sh", "sample", "try", "mock",
                               "--", "bash", argument, code=2)
            self.assertIn("held-out", result)
        self.assertFalse((self.ga / "runs/sample").exists())

    def fingerprint(self):
        # Cover both repositories, including Git metadata, links and empty directories.
        tree = {}
        root = self.root.parent
        for path in root.rglob("*"):
            stat = path.lstat()
            if path.is_symlink():
                content = os.readlink(path)
            elif path.is_file():
                content = hashlib.sha256(path.read_bytes()).digest()
            else:
                content = None
            tree[path.relative_to(root)] = (stat.st_mode, stat.st_mtime_ns, content)
        return tree

    def assert_checkout_refused(self, campaign, reason, cwd=None):
        before = self.fingerprint()
        wrappers = (
            ("run_agent.sh", ["--task", "fixture task"]),
            ("commit.sh", []),
            ("commit.sh", ["Update sample", "--", "src/sample"]),
            ("submit_job.sh", ["sample", "try", "mock", "--", "true"]),
            ("notify.sh", ["info", "test"]), ("wait_job.sh", ["123"]),
            ("cancel_job.sh", ["123"]), ("ledger.py", ["status"]),
        )

        for wrapper, args in wrappers:
            with self.subTest(wrapper=wrapper, reason=reason, path=campaign):
                result = self.call(campaign / "bin" / wrapper, *args, code=2, cwd=cwd)
                self.assertIn(reason, result)
                self.assertNotIn("STOP", result)
                self.assertNotIn("stages", result)
        # Exercise the approval preflight without invoking the human-only utility.
        for mode in ("--checkout", "--inventory", "--check"):
            result = self.call(sys.executable, "-IB", campaign / "hooks/guard.py",
                               mode, code=2, cwd=cwd)
            self.assertIn(reason, result)
            self.assertNotIn("STOP", result)
        self.assertEqual(before, self.fingerprint())

    def test_copied_checkout_refuses_all_entry_points(self):
        copy = self.root.parent / "copy"
        shutil.copytree(self.root, copy)
        (self.root / "src/sample").write_text("unrelated edit in original")
        (copy / "src/sample").write_text("unrelated edit in copy")
        self.assert_checkout_refused(copy / "gpu_agent", "configured campaign checkout")
        for directory in ("hooks", "bin"):
            path = copy / "gpu_agent" / directory
            saved = path.with_suffix(".saved")
            path.rename(saved)
            path.symlink_to(self.ga / directory, target_is_directory=True)
            self.assert_checkout_refused(copy / "gpu_agent", "symlink")
            path.unlink()
            saved.rename(path)

    def test_linked_campaign_rejected_before_reading_original_state(self):
        copy = self.root.parent / "recovery copy"
        shutil.copytree(self.root, copy, ignore=shutil.ignore_patterns("gpu_agent"))
        linked = copy / "gpu_agent"
        linked.symlink_to(self.ga, target_is_directory=True)
        (self.root / "src/sample").write_text("preserve this edit")
        # Absolute invocation from the original checkout and relative from its parent.
        self.assert_checkout_refused(linked, "symlink")

        original = self.ga.relative_to(copy.parent)
        before = self.fingerprint()
        result = self.call(original / "bin/run_agent.sh", "--dry-run", cwd=copy.parent)
        self.assertIn("Offline checks passed", result)
        self.assertEqual(before, self.fingerprint())

        (self.ga / "STOP").touch()
        self.assert_checkout_refused(linked.relative_to(copy.parent), "symlink", cwd=copy.parent)

        # A valid checkout can still be addressed from outside its working tree.
        before = self.fingerprint()
        result = self.call(original / "bin/commit.sh", cwd=copy.parent, code=2)
        self.assertIn("STOP", result)
        self.assertNotIn("symlink", result)
        self.assertEqual(before, self.fingerprint())

    def test_single_task_usage(self):
        self.assertIn("finished", self.driver("--task", "fixture task"))
        report = json.loads((self.state / "codex_usage.json").read_text())
        self.assertEqual(len(report), 1)
        self.assertEqual(next(iter(report.values()))["new_tokens"], 10)
        self.call("git", "diff", "--exit-code", "--", "gpu_agent/state")
        self.assertFalse((self.ga / "STOP").exists())

    def test_unfinished_work_and_other_controller(self):
        with (self.state / "codex.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertIn("another Codex", self.driver("--task", "fixture task", code=1))
        (self.root / "src/new").touch()
        self.assertIn("unfinished", self.driver("--task", "fixture task", code=1))
        self.assertFalse((self.root / "called").exists())

    def test_open_job(self):
        (self.state / "ledger.json").write_text('{"jobs":{"123":{"result":null}},"stages":{}}')
        self.assertIn("outstanding", self.driver("--task", "fixture task", code=2))
        self.assertFalse((self.root / "called").exists())

    def test_legacy_guard_in_isolation(self):
        (self.ga / "tests").mkdir()
        test = self.ga / "tests/test_guard.py"
        shutil.copy(GA / "tests/test_guard.py", test)
        self.assertIn("ok", self.call(sys.executable, "-B", str(test)))

    def test_other_branch(self):
        self.call("git", "switch", "main")
        self.assertIn("expected branch", self.driver("--task", "fixture task", code=2))
        self.assertFalse((self.root / "called").exists())

    def test_cumulative_budget(self):
        config = self.ga / "config.env"
        config.write_text(config.read_text().replace("TOTAL=0", "TOTAL=130"))
        self.fixture_manifest()
        self.assertIn("state changed", self.driver("--task", "fixture task", code=1))
        self.assertIn("budget exhausted", (self.ga / "STOP").read_text())
        self.assertIn("STOP", self.driver("--task", "fixture task", code=2))

    def test_cli_failure_does_not_retry(self):
        self.fake("codex", 'open("calls", "a").write("x")\nraise SystemExit(7)')
        self.assertIn("No retry", self.driver("--task", "fixture task", code=7))
        self.assertEqual((self.root / "calls").read_text(), "x")

    def test_only_named_files_committed(self):
        (self.root / "src/sample").write_text("after")
        (self.root / "src/new[1]").touch()
        (self.root / "src/new1").touch()
        (self.state / "token_usage.json").write_text('{"campaign_new_tokens":124}')
        (self.state / "DECISIONS.md").write_text("operator edit")
        self.call("gpu_agent/bin/commit.sh", "Update sample", "--", "src/sample", "src/new[1]")
        self.assertIn("OpenAI Codex", self.call("git", "log", "-1", "--format=%B"))
        self.assertEqual(self.call("git", "diff", "--name-only", "HEAD^", "HEAD"),
                         "src/new[1]\nsrc/sample\n")
        self.assertEqual(self.call("git", "status", "--porcelain"),
                         " M gpu_agent/state/DECISIONS.md\n M gpu_agent/state/token_usage.json\n"
                         "?? src/new1\n")
        self.call("git", "diff", "--cached", "--exit-code")

    def test_index_and_secrets(self):
        (self.root / "src/sample").write_text("fake_value")
        self.call("gpu_agent/bin/commit.sh", "Test", "--", "src/sample", code=1)
        self.call("git", "diff", "--cached", "--exit-code")
        self.call("git", "add", "src/sample")
        self.call("gpu_agent/bin/commit.sh", "Test", "--", "src/sample", code=2)
        self.assertEqual(self.call("git", "diff", "--cached", "--name-only"), "src/sample\n")


if __name__ == "__main__":
    unittest.main()
