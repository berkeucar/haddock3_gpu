# Campaign progress

One entry per debugging try or verdict. Newest at the bottom. The agent keeps
this current; the user reads it instead of the transcripts.

Format:
    ## <stage> try N/12 — <date time>
    hypothesis : what you expected and why
    change     : what you actually changed (files, commit)
    job        : <jobid> <partition> <run_dir>
    result     : what happened, with numbers
    conclusion : what this rules in or out; next action

---

## stage0_baseline — not started
Campaign has not begun. Start with `gpu_agent/bin/run_agent.sh`.

## stage0_baseline — session 1 BLOCKED, no tries used — 2026-12-14 23:20
hypothesis : n/a (session setup)
change     : none to code. Wrote state/HANDOFF.md and this entry. Neither is
             committed, because commit.sh could not run.
job        : none submitted. Ledger untouched (0/12 tries, 0/3 validations).
result     : every Bash command that runs a program or writes anything is
             denied with "This command requires approval": ledger.py, plain
             `python3 -c`, `git status`, submit_job.sh, notify.sh, commit.sh.
             Cause: run_agent.sh uses `--print --permission-mode acceptEdits`,
             and claude/settings.json has no `permissions.allow`. Headless
             sessions therefore cannot submit jobs, commit or email. The
             --dry-run preflight does not test a tool call, so it passed.
conclusion : only the user can fix this. Both files are frozen. Options are in
             HANDOFF.md: allow "Bash" in claude/settings.json, or use
             bypassPermissions; then re-run approve_plan.sh. Because notify.sh
             cannot run, later sessions will end at once while the block lasts.
             After three short sessions the driver itself emails the user
             action-needed. The read-only groundwork for stage0 is recorded in
             HANDOFF.md. Two findings: the original emref is 05_emref, and
             flexref/emref inherit seeds through io.json.

## stage0_baseline — session 2 started, block lifted — 2026-12-14 23:35
Bash tool calls now run. Ledger reconciled (no jobs), stage0_baseline started,
branch gpu-dev at 3105ef38 confirmed. DECISIONS.md has no entries yet.
Next: env setup, platform check try on hpce705, reseed proof, rigidbody stage.
