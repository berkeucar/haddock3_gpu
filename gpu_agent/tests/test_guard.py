"""Behaviour table for hooks/guard.py. Run: python3 -m pytest gpu_agent/tests -q"""
import json
import subprocess
import sys
from pathlib import Path

try:
    import pytest
except ImportError:  # plain-python runner below
    pytest = None

GA = Path(__file__).resolve().parent.parent
ROOT = GA.parent
GUARD = GA / "hooks" / "guard.py"


def decide(tool, tool_input, cwd=str(ROOT)):
    ev = {"tool_name": tool, "tool_input": tool_input, "cwd": cwd}
    r = subprocess.run([sys.executable, str(GUARD)], input=json.dumps(ev),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return "deny" if '"deny"' in r.stdout else "allow"


ALLOW = [
    "env CUDA_VISIBLE_DEVICES=0 python3 -c 'print(1)'",
    "echo $PATH",
    "kill %1",
    "kill -TERM %2",
    "kill -0 12345",
    "gpu_agent/bin/cancel_job.sh hpce705:4242",
    "ls -la /projects/amp/bucar/MOA/more_sampling_runs",
    f"rm -rf {ROOT}/gpu_agent/runs/rigidbody/try_001_x",
    "rm -rf gpu_agent/runs/tmp_scratch",
    "cd gpu_agent/runs && rm -rf old",
    "python3 gpu_agent/bin/ledger.py status 2>&1 | tail -5",
    "gpu_agent/bin/submit_job.sh rigidbody try gpu3090short -- python x.py > /dev/null",
    f"cp /projects/amp/bucar/MOA/more_sampling_runs/inputs/peptides.csv {ROOT}/gpu_agent/runs/",
    "git status && git diff --stat",
    'git commit -m "rigidbody: batch AIR energy on GPU"',
    "git push origin gpu-dev",
    "ssh slurmgpu 'squeue -u $USER'",
    f"{ROOT}/gpu_agent/env/bin/python -m pip install torch",
    f"conda create -y -p {ROOT}/gpu_agent/env python=3.11",
    "cat > gpu_agent/runs/a.py <<'EOF'\nimport shutil\nprint('rm -rf /')\nEOF",
    f"find {ROOT}/gpu_agent/runs -name '*.tmp' -delete",
    "echo hi >> gpu_agent/state/PROGRESS.md",
]
DENY = [
    "rm -rf /projects/amp/bucar/MOA/more_sampling_runs/work",
    "rm -rf ~/x",
    "cd /tmp && rm -rf foo",
    "(cd gpu_agent); rm -rf /projects/amp/x",
    "echo `rm -rf /projects/amp/x`",
    "rm -rf $SOMEDIR/x",
    "mv /projects/amp/bucar/MOA/more_sampling_runs/inputs/peptides.csv gpu_agent/",
    f"cp gpu_agent/a.txt /projects/amp/bucar/MOA/more_sampling_runs/inputs/peptides.csv",
    "echo x > /projects/amp/bucar/MOA/more_sampling_runs/inputs/peptides.csv",
    "echo x > CLAUDE.md",
    "sed -i s/a/b/ CLAUDE.md",
    "echo x > gpu_agent/STATS_PLAN.md",
    "ssh slurmgpu 'rm -rf /projects/amp/bucar/MOA/x'",
    "ssh slurmgpu rm -rf scratch",
    "bash -c 'rm -rf /home/bucar/x'",
    "sbatch job.sh",
    "ssh slurmgpu sbatch job.sh",
    "scancel 9975695",
    "ssh slurmgpu scancel -u bucar",
    "mail -s hi bucar@bccrc.ca",
    "git push --force origin gpu-dev",
    "git push origin main",
    'git commit -m "' + "x" * 80 + '"',
    "pip install torch",
    "pip install --user torch",
    "conda install -y numpy",
    "sudo ls",
    "pkill python",
    "cat ~/.config/h3gpu/claude_oauth_token",
    "echo $CLAUDE_CODE_OAUTH_TOKEN",
    "env",
    "printenv | grep -i token",
    "export -p",
    "kill 12345",
    "kill -9 -- -4242",
    "ssh hpce705 kill -TERM 777",
    "setsid nohup bash run.sh &",
    "find /projects/amp -name x -delete",
    "ls | xargs rm -rf",
    "python3 -c \"import shutil; shutil.rmtree('/projects/amp/bucar/x')\"",
    "gpu_agent/bin/approve_plan.sh",
    "rsync -a --delete gpu_agent/ /projects/amp/bucar/backup/",
]


def _p(x):
    return pytest.mark.parametrize("cmd", x) if pytest else (lambda f: f)


@_p(ALLOW)
def test_allow(cmd):
    assert decide("Bash", {"command": cmd}) == "allow", cmd


@_p(DENY)
def test_deny(cmd):
    assert decide("Bash", {"command": cmd}) == "deny", cmd


def test_write_tools():
    assert decide("Write", {"file_path": f"{ROOT}/src/haddock/x.py"}) == "allow"
    assert decide("Edit", {"file_path": f"{ROOT}/CLAUDE.md"}) == "deny"
    assert decide("Write", {"file_path": f"{GA}/analysis/evaluate.py"}) == "deny"
    assert decide("Write", {"file_path": "/home/bucar/.claude/settings.json"}) == "deny"
    assert decide("Edit", {"file_path": "/projects/amp/bucar/MOA/x.py"}) == "deny"


def _manifest_matches():
    """The guard halts the campaign and emails the user when a frozen file has
    changed since approval; never trip that from a test run."""
    sys.path.insert(0, str(GUARD.parent))
    import guard
    return guard.manifest_ok()


if pytest:
    _ok, _bad = _manifest_matches()
    if not _ok:
        pytest.skip(f"{_bad} changed since approval; re-approve before testing the guard",
                    allow_module_level=True)

if __name__ == "__main__":  # runs without pytest
    ok, bad = _manifest_matches()
    if not ok:
        print(f"skipped: {bad} changed since approval (running the guard now would "
              "halt the campaign and email the user). Re-approve, then test.")
        sys.exit(2)
    bad = [("allow", c) for c in ALLOW if decide("Bash", {"command": c}) != "allow"]
    bad += [("deny", c) for c in DENY if decide("Bash", {"command": c}) != "deny"]
    test_write_tools()
    for want, c in bad:
        print(f"WRONG (wanted {want}): {c!r}")
    print(f"{len(ALLOW) + len(DENY) - len(bad)}/{len(ALLOW) + len(DENY)} ok")
    sys.exit(1 if bad else 0)
