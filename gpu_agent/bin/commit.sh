#!/bin/bash
# Operator helper. Commit only the named files and push only on explicit request.
#   gpu_agent/bin/commit.sh [--push] "subject" -- src/path/to/file ...
set -euo pipefail
GA=$(CDPATH= cd -L -- "$(dirname -- "$0")/.." && pwd -L)
python3 -IB "$GA/hooks/guard.py" --check
source "$GA/config.env"
cd "$AGENT_ROOT"
push=0
if [[ ${1:-} == --push ]]; then push=1; shift; fi
if [[ $# -lt 3 || $2 != -- || -z $1 || $1 == *$'\n'* || $1 == *$'\r'* ]]; then
  echo 'usage: commit.sh [--push] "subject" -- path [path ...]' >&2
  exit 2
fi
msg=$1; shift 2
(( ${#msg} <= 72 )) || { echo 'subject exceeds 72 characters' >&2; exit 2; }
[[ $(git branch --show-current) == gpu-dev && $GIT_BRANCH == gpu-dev && $GIT_REMOTE == origin ]] \
  || { echo 'expected origin/gpu-dev' >&2; exit 2; }
git diff --cached --quiet || { echo 'index already contains changes, leaving it untouched' >&2; exit 2; }

# Validate the exact paths before touching the index. No recursive staging or reset.
python3 -IB - "$msg" "$@" <<'PY'
import os, re, sys
from pathlib import Path

root = Path.cwd()
secrets = [os.environ[k].encode() for k in (
    "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "CODEX_API_KEY"
) if os.environ.get(k)]

def check(data):
    if re.search(rb"sk-[A-Za-z0-9_-]{12,}", data) or any(s in data for s in secrets):
        sys.exit("possible credential in commit")

check(sys.argv[1].encode())
for name in sys.argv[2:]:
    p = Path(name)
    if (p.is_absolute() or ".." in p.parts or p.resolve() != root / p or
            not p.is_file() or p.stat().st_size > 20 * 1024**2):
        sys.exit("expected a regular repository-relative file of at most 20 MiB")
    if not (name.startswith("src/") or name in ("gpu_agent/state/HANDOFF.md",
            "gpu_agent/state/PROGRESS.md") or name.startswith("gpu_agent/runs/")):
        sys.exit("path outside campaign outputs")
    check(p.read_bytes())
PY
git --literal-pathspecs add -- "$@"
git diff --cached --quiet && { echo 'nothing to commit'; exit 0; }
git --literal-pathspecs commit --only -m "$msg" \
  -m "Co-Authored-By: OpenAI Codex <noreply@openai.com>" -- "$@"
if (( push )); then
  GIT_TERMINAL_PROMPT=0 timeout 120 git push origin gpu-dev
fi
