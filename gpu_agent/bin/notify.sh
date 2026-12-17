#!/bin/bash
# Email the user. The only sanctioned way for the agent to send mail.
#   notify.sh <level> "<subject>" [body-file | -]
# level: info | action-needed | failure | tokens | done
# info mails are capped at MAX_EMAILS_PER_DAY; the rest always go out.
set -euo pipefail
GA=$(CDPATH= cd -L -- "$(dirname -- "$0")/.." && pwd -L)
python3 -IB "$GA/hooks/guard.py" --checkout
source "$GA/config.env"

level=${1:?level}; subject=${2:?subject}; src=${3:--}
case $level in info|action-needed|failure|tokens|done) ;; *) echo "bad level $level" >&2; exit 2;; esac

body=$(if [ "$src" = - ]; then cat; else cat "$src"; fi)
stage=$(python3 "$GA/bin/ledger.py" current 2>/dev/null || echo "?")
branch=$(git -C "$AGENT_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "?")
commit=$(git -C "$AGENT_ROOT" rev-parse --short HEAD 2>/dev/null || echo "?")
full="$body

--
haddock3_gpu agent | stage: $stage | branch: $branch @ $commit
Status:  python3 $GA/bin/ledger.py status
Stop:    touch $GA/STOP
Log:     $GA/state/PROGRESS.md"

log=$GA/state/emails.log
mkdir -p "$GA/state"
today=$(date +%F)
sent_today=$(grep -c "^$today .* SENT " "$log" 2>/dev/null || true)
if [ "$level" = info ] && [ "${sent_today:-0}" -ge "$MAX_EMAILS_PER_DAY" ]; then
  echo "$(date '+%F %T') $level SKIPPED(rate) $subject" >> "$log"
  echo "rate-limited: logged, not sent"; exit 0
fi

subj="[haddock3_gpu][$level] $subject"
if printf '%s\n' "$full" | timeout 60 ssh -o BatchMode=yes "$MAIL_HOST" "mail -s $(printf '%q' "$subj") $USER_EMAIL" \
   || printf '%s\n' "$full" | timeout 60 mail -s "$subj" "$USER_EMAIL"; then
  echo "$(date '+%F %T') $level SENT $subject" >> "$log"; echo sent
else
  echo "$(date '+%F %T') $level FAILED $subject" >> "$log"; echo "mail failed" >&2; exit 1
fi
