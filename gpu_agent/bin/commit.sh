#!/bin/bash
# Commit everything tracked/unignored and push to GIT_BRANCH.
#   commit.sh "<concise message, <= 72 chars>"
# Push failures do not fail the commit: they are logged, and the first one of
# a day emails the user (credentials are a human task).
set -euo pipefail
GA=$(cd "$(dirname "$0")/.." && pwd); source "$GA/config.env"
msg=${1:?message}
[[ $msg == *$'\n'* ]] && { echo "one line only" >&2; exit 2; }
(( ${#msg} <= 72 )) || { echo "message is ${#msg} chars; keep it <= 72" >&2; exit 2; }
cd "$AGENT_ROOT"
br=$(git rev-parse --abbrev-ref HEAD)
[ "$br" = "$GIT_BRANCH" ] || { echo "on $br, expected $GIT_BRANCH" >&2; exit 2; }
git add -A
big=$(git diff --cached --name-only -z | xargs -0 -r du -k 2>/dev/null \
        | awk '$1 > 20480 {print $2}' || true)
[ -z "$big" ] || { echo "refusing files > 20 MB: $big" >&2; git reset -q; exit 2; }
# Never commit a credential: the agent's environment holds the CLI token.
if git diff --cached | grep -qE 'sk-ant-[A-Za-z0-9_-]{10,}' ||
   { [ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] &&
     git diff --cached | grep -qF -- "$CLAUDE_CODE_OAUTH_TOKEN"; }; then
  echo "refusing: staged changes contain an Anthropic token; remove it" >&2
  git reset -q; exit 2
fi
git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
git commit -q -m "$msg" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
echo "committed $(git rev-parse --short HEAD): $msg"
if GIT_TERMINAL_PROMPT=0 timeout 120 git push -q "$GIT_REMOTE" "$GIT_BRANCH" 2>"$GA/state/push.err"; then
  echo pushed
else
  echo "$(date '+%F %T') push failed: $(head -1 "$GA/state/push.err")" >> "$GA/state/push_failures.log"
  if [ "$(grep -c "^$(date +%F)" "$GA/state/push_failures.log")" -eq 1 ]; then
    "$GA/bin/notify.sh" action-needed "git push failing" <<<"git push to $GIT_REMOTE/$GIT_BRANCH failed: $(cat "$GA/state/push.err")
Commits are kept locally and will go out with the next successful push." || true
  fi
  echo "push failed (logged); commit kept locally"
fi
