#!/bin/bash
# Unattended driver: runs Claude Code sessions until the campaign ends.
#
#   bin/run_agent.sh [--dry-run] [--max-sessions N]
#
# One session per invocation of the CLI; when a session ends (context full,
# stage finished, crash) the next one starts and reads state/HANDOFF.md. Stops
# on: STOP file, all stages terminal, session cap, or repeated instant failures.
# When the Claude plan's usage limit is hit it waits for the reset (emailing
# once) and carries on. Safe to run under nohup; safe to re-run after a reboot.
#
# Authentication: an unattended run needs a long-lived login. Create one with
# `claude setup-token` and save the token, alone, in
# ~/.config/h3gpu/claude_oauth_token (chmod 600), or set H3GPU_TOKEN_FILE.
# An exported CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY also works.
set -uo pipefail
GA=$(cd "$(dirname "$0")/.." && pwd)
source "$GA/config.env"
cd "$AGENT_ROOT"

dry=0; max=${MAX_SESSIONS:-300}
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) dry=1; shift;;
    --max-sessions) max=$2; shift 2;;
    *) echo "usage: $0 [--dry-run] [--max-sessions N]" >&2; exit 2;;
  esac
done

# The desktop app's bundled CLI lives in a versioned directory that app updates
# replace, so look it up again before every session.
find_cli() { command -v claude || ls -d "$HOME"/.claude/remote/ccd-cli/* 2>/dev/null | sort -V | tail -1; }
CLI=$(find_cli)
[ -x "$CLI" ] || { echo "no claude CLI found" >&2; exit 1; }
mkdir -p "$GA/state" "$GA/runs" "$GA/logs"

TOKEN_FILE=${H3GPU_TOKEN_FILE:-$HOME/.config/h3gpu/claude_oauth_token}
if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}${ANTHROPIC_API_KEY:-}" ] && [ -f "$TOKEN_FILE" ]; then
  [ "$(stat -c %a "$TOKEN_FILE")" = 600 ] || { echo "run: chmod 600 $TOKEN_FILE" >&2; exit 1; }
  CLAUDE_CODE_OAUTH_TOKEN=$(tr -d '[:space:]' < "$TOKEN_FILE"); export CLAUDE_CODE_OAUTH_TOKEN
fi

die() { echo "$(date '+%F %T') FATAL $*" | tee -a "$GA/logs/driver.log" >&2
        "$GA/bin/notify.sh" action-needed "driver cannot start" <<<"$*" || true; exit 1; }

# The CLI prints e.g. "You've hit your 5-hour limit · resets 3:40am (America/Vancouver)".
LIMIT_RE="hit your .*limit|usage limit"
# Epoch seconds of the reset named in such a line; nothing if it cannot be read.
reset_epoch() {
  local when tz t
  when=$(sed -nE 's/.*resets ([^(]*[^ (]).*/\1/p' <<<"$1" | tr -d ,)
  tz=$(sed -nE 's/.*resets [^(]*\(([^)]*)\).*/\1/p' <<<"$1")
  [ -n "$when" ] || return 0
  if [ -n "$tz" ]; then t=$(TZ=$tz date -d "$when" +%s 2>/dev/null) || return 0
  else t=$(date -d "$when" +%s 2>/dev/null) || return 0; fi
  (( t <= $(date +%s) )) && t=$((t + 86400))   # "3:40am" already past today
  echo "$t"
}

# --- preflight -------------------------------------------------------------
[ -f "$GA/state/approvals.json" ] || die "STATS_PLAN.md is not approved. Run bin/approve_plan.sh."
GA=$GA python3 - <<'PY' || die "a frozen file changed since approval; re-run bin/approve_plan.sh"
import hashlib, json, os, sys
from pathlib import Path
ga = Path(os.environ["GA"])
man = json.loads((ga / "state/approvals.json").read_text())["manifest"]
bad = [f for f, h in man.items()
       if not (ga / f).exists() or hashlib.sha256((ga / f).read_bytes()).hexdigest() != h]
if bad:
    print("changed:", bad, file=sys.stderr)
sys.exit(1 if bad else 0)
PY
[ -f "$GA/STOP" ] && die "gpu_agent/STOP exists; remove it to start."
br=$(git rev-parse --abbrev-ref HEAD)
[ "$br" = "$GIT_BRANCH" ] || die "on branch $br, expected $GIT_BRANCH"
timeout 60 ssh -o BatchMode=yes "$SLURM_HOST" true || die "cannot ssh to $SLURM_HOST"
python3 "$GA/bin/ledger.py" status >/dev/null || die "ledger is unreadable"
# A real headless session with the agent's own settings must log in AND run a
# program that needs permission (read-only commands like `cat` are approved
# automatically): python prints a hash of a random file, which the model cannot
# work out by itself.
echo "$(od -An -N8 -tx8 /dev/urandom | tr -d ' \n')" > "$GA/state/toolcheck.tmp"
nonce=$(sha256sum "$GA/state/toolcheck.tmp" | cut -c1-16)
ping=$(timeout 180 "$CLI" --print --model haiku \
         --permission-mode acceptEdits \
         --settings "$GA/claude/settings.json" --setting-sources user,project \
         "Use the Bash tool to run exactly this command:
python3 -c \"import hashlib; print(hashlib.sha256(open('gpu_agent/state/toolcheck.tmp','rb').read()).hexdigest()[:16])\"
Then reply with only the text it printed. Do not use any other tool." </dev/null 2>&1)
rm -f "$GA/state/toolcheck.tmp"
if ! grep -qF -- "$nonce" <<<"$ping"; then
  lim=$(grep -aiE "$LIMIT_RE" <<<"$ping" | tail -1)
  [ -n "$lim" ] && die "the Claude usage limit is reached: $lim
Start the driver again after the reset."
fi
grep -qF -- "$nonce" <<<"$ping" || die "a headless session could not log in or could not run a shell command,
so the agent would be blocked. Session output:
$(head -c 600 <<<"$ping")

If it is the login: run 'claude setup-token' (in a terminal, as you), save the
token alone in $TOKEN_FILE, chmod 600 it.
If it is permissions: check permissions.allow in claude/settings.json.
Then re-run bin/run_agent.sh --dry-run."

if [ "$dry" = 1 ]; then
  echo "dry run OK"; echo "  cli      : $CLI"; echo "  branch   : $br @ $(git rev-parse --short HEAD)"
  how="saved CLI login"; [ -n "${ANTHROPIC_API_KEY:-}" ] && how="ANTHROPIC_API_KEY"
  [ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && how="long-lived token"
  echo "  login    : ok ($how); a headless session ran a shell command"
  echo "  stage    : $(python3 "$GA/bin/ledger.py" current)"
  python3 "$GA/bin/ledger.py" status; exit 0
fi

# --- session loop ----------------------------------------------------------
n=0; quick=0; limit_mailed=0
# Log numbers continue from earlier driver runs, so no log is ever appended to.
id=$(ls "$GA"/logs/ 2>/dev/null | sed -nE 's/^session_0*([0-9]+)_.*/\1/p' | sort -n | tail -1)
id=${id:-0}
"$GA/bin/notify.sh" info "campaign started" <<<"Driver up on $(hostname). First stage: $(python3 "$GA/bin/ledger.py" current)." || true

while :; do
  [ -f "$GA/STOP" ] && { echo "STOP present; exiting" | tee -a "$GA/logs/driver.log"; break; }
  stage=$(python3 "$GA/bin/ledger.py" current)
  [ "$stage" = DONE ] && { "$GA/bin/notify.sh" done "campaign finished" \
      <<<"$(python3 "$GA/bin/ledger.py" status)" || true; break; }
  (( n >= max )) && { "$GA/bin/notify.sh" action-needed "session cap reached" \
      <<<"$n sessions run; stage $stage still open. Raise MAX_SESSIONS to continue." || true; break; }

  n=$((n + 1)); id=$((id + 1))
  log="$GA/logs/session_$(printf %04d "$id")_${stage}.log"
  echo "$(date '+%F %T') session $id stage $stage -> $log" | tee -a "$GA/logs/driver.log"
  python3 "$GA/bin/ledger.py" reconcile >>"$log" 2>&1 || true

  { echo "# Session $n, stage $stage, $(date '+%F %T')"
    echo
    cat "$GA/claude/stage_prompt.md"
    echo
    # gpu-dev is cut from 3105ef38, which predates these files: carry them over.
    echo "## Project rules from the main branch (binding on gpu-dev, where these files do not exist)"
    for f in CLAUDE.md AI-POLICY.md; do
      echo; echo "### main:$f"; echo '```markdown'
      git show "main:$f" 2>/dev/null || echo "(main:$f not found)"
      echo '```'
    done
    echo
    echo "## Current stage: $stage"
    echo
    echo '### Ledger'
    echo '```'; python3 "$GA/bin/ledger.py" status; echo '```'
    if [ -s "$GA/state/HANDOFF.md" ]; then
      echo; echo '### state/HANDOFF.md from the previous session'
      echo '```markdown'; cat "$GA/state/HANDOFF.md"; echo '```'
    else
      echo; echo "No handoff: this is the first session of the campaign."
    fi; } > "$GA/state/session_prompt.md"

  CLI=$(find_cli)
  pre=$(stat -c %s "$log")
  start=$(date +%s)
  "$CLI" --print \
      --model "$CLAUDE_MODEL" \
      --permission-mode acceptEdits \
      --settings "$GA/claude/settings.json" \
      --setting-sources user,project \
      --add-dir "$REF_ROOT" \
      --append-system-prompt "$(cat "$GA/AGENT_BRIEF.md")" \
      < "$GA/state/session_prompt.md" >>"$log" 2>&1
  rc=$?
  dur=$(( $(date +%s) - start ))
  echo "$(date '+%F %T') session $id ended rc=$rc after ${dur}s" | tee -a "$GA/logs/driver.log"

  # Usage limit of the Claude plan: wait for the reset; it is not a failure.
  lim=$(tail -c +$((pre + 1)) "$log" | tail -5 | grep -aiE "$LIMIT_RE" | tail -1)
  if [ -n "$lim" ]; then
    now=$(date +%s); wake=$(reset_epoch "$lim")
    [ -n "$wake" ] || wake=$((now + 1800))          # unreadable: retry in 30 min
    wake=$((wake + 120))
    (( wake - now > 7 * 86400 )) && wake=$((now + 7 * 86400))
    msg="Claude usage limit reached: $lim
Driver paused until $(date -d "@$wake" '+%F %T %Z'), then it carries on by itself.
Jobs on slurmgpu and $BASELINE_HOST keep running meanwhile."
    echo "$(date '+%F %T') paused until $(date -d "@$wake" '+%F %T') ($lim)" | tee -a "$GA/logs/driver.log"
    if (( limit_mailed == 0 )); then
      "$GA/bin/notify.sh" info "paused: Claude usage limit" <<<"$msg
Later pauses in this driver run are only written to logs/driver.log." || true
      limit_mailed=1
    fi
    while (( $(date +%s) < wake )) && [ ! -f "$GA/STOP" ]; do sleep 60; done
    quick=0; continue
  fi

  # A session that dies in under two minutes is broken, not busy.
  if (( dur < 120 )); then
    quick=$((quick + 1))
    if (( quick >= 3 )); then
      "$GA/bin/notify.sh" action-needed "driver stopped: sessions failing immediately" \
        <<<"Three sessions in a row ended in under 2 minutes (last rc=$rc). Tail of $log:
$(tail -30 "$log")" || true
      break
    fi
    sleep 60
  else
    quick=0
  fi
  sleep 10
done
echo "$(date '+%F %T') driver exit after $n sessions" | tee -a "$GA/logs/driver.log"
