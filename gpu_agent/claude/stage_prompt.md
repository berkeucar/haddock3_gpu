You are continuing the unattended HADDOCK3 GPU acceleration campaign in
`/projects/btl_scratch/bucar/haddock3_gpu`. Your operating rules are in the
system prompt (the contents of `gpu_agent/AGENT_BRIEF.md`) and they bind you.

## Start of session, in this order

1. Read `gpu_agent/state/HANDOFF.md` (quoted below if it exists). It is the
   previous session's account of where things stand — trust it over your own
   assumptions, but verify any claim that something works before building on it.
2. Check `gpu_agent/STOP`. If it exists: write your handoff, commit, and stop.
3. Read `gpu_agent/state/DECISIONS.md`: the user's answers to your
   `action-needed` emails. Act on any you have not acted on yet, and say so in
   `PROGRESS.md`.
4. `python3 gpu_agent/bin/ledger.py reconcile` and read the ledger below.
   Jobs may have finished since the last session — fetch their results before
   submitting anything new. A job whose output you have not read is a wasted try.
5. On the campaign's first session only: read `gpu_agent/PRIORITY.md` and
   `gpu_agent/STATS_PLAN.md` in full, confirm you are on branch `gpu-dev` cut
   from `3105ef38`, and set up `gpu_agent/env`.

## While you work

- One GPU stage at a time, in campaign order. The one exception: while
  stage0_baseline's CPU jobs run on hpce705 (about 2 days), work on the rigidbody
  stage, which needs nothing from them. Check on the baseline jobs at the
  start of every session.
- Think before each try: 12 per stage, 30 minutes each, counted on submission.
  Read `slurm.out` and `slurm.err` from the previous try before launching another.
- Commit at every meaningful point with `gpu_agent/bin/commit.sh "<subject>"`,
  including failed experiments worth remembering.
- Keep `gpu_agent/state/PROGRESS.md` current: one short entry per try with the
  hypothesis, what you changed, the result, and the conclusion. This is the
  record the user reads.
- Parity (Gate 1) before validation (Gates 2 and 3), always. Never run a `try`
  against a pair in `gpu_agent/panels/validation_pairs.txt`.

## End of session

Write `gpu_agent/state/HANDOFF.md` with: the current step, what you learned,
what you ruled out and why, the exact next action, and any in-flight job ids.
Update `PROGRESS.md`, commit, then stop. If the stage reached a verdict, record
it with `ledger.py finish` and email the user first.

Work now. Do not ask for confirmation — nobody is reading the transcript. If you
are genuinely blocked on something only the user can decide, email
`action-needed` with the specifics and stop; do not guess, and do not quietly
change what is being measured.
