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
        (self.root / "AGENTS.md").write_text("fixture")
        for path in ("AGENT_BRIEF.md", "README.md", "STATS_PLAN.md", "PRIORITY.md",
                     "analysis/collect_metrics.py", "analysis/evaluate.py",
                     "analysis/stage_timing.py", "analysis/out/per_run_stage_seconds.csv",
                     "panels/dev_pairs.txt", "panels/pair_index.csv"):
            (self.ga / path).parent.mkdir(exist_ok=True, parents=True)
            (self.ga / path).write_text(f"fixture {path}\n")
        (self.ga / "panels/validation_pairs.txt").write_text("HELD_OUT\n")
        (self.root / "src").mkdir()
        (self.root / "src/sample").write_text("before")
        (self.ga / "config.env").write_text(
            f"AGENT_ROOT={self.root}\nGA=$AGENT_ROOT/gpu_agent\nAGENT_ENV=$GA/env\n"
            "GIT_BRANCH=gpu-dev\nGIT_REMOTE=origin\nSLURM_HOST=fake\nBASELINE_HOST=local\n"
            "TRY_PARTITIONS=mock\nTRY_MINUTES=30\nMAX_CONCURRENT_GPU_JOBS=2\n"
            "MAX_TRIES=12\nMAX_VALIDATIONS=3\nSTAGES=sample\nTOKEN_BUDGET_TOTAL=0\n"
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
        self.assertFalse((self.ga / "runs").exists())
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
        self.assertEqual(shlex.split(job["desc"])[:4],
                         [sys.executable, script.name, "PAIR_A PAIR_B", "8"])

    def test_held_out_arguments_and_filenames_with_spaces(self):
        script = self.root / "script with spaces"
        script.write_text("HELD_OUT\n")
        for argument in (script.name, "dev HELD_OUT"):
            result = self.call("gpu_agent/bin/submit_job.sh", "sample", "try", "mock",
                               "--", "bash", argument, code=2)
            self.assertIn("held-out", result)
        self.assertFalse((self.ga / "runs").exists())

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
