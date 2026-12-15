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

## stage0_baseline try 1/12 — 2026-12-14 23:39
hypothesis : (A) hpce705 reproduces the original emref bit for bit when given
             the original flexref models and seeds; (B) the reseed recipe
             (+20000 on every seletop output seed, decoded/re-encoded with
             jsonpickle) reaches the CNS inputs.
change     : runs/stage0_baseline/eval/scripts/{prep_arm.py,run_arm.sh,
             try_platform.sh,compare_platform.py}. prep_arm.py copies the
             needed step folders of the original run into the job dir,
             repoints every path in io.json with jsonpickle, adds the seed
             offset, and runs `haddock3 arm.cfg --extend-run run` with the
             unmodified reference install.
job        : hpce705:2931576 hpce705 runs/stage0_baseline/try_001_20261214-233951
result     : (A) dev pair PeNi4_vs_ompC_ATCC_25922, 400/400 emref models have
             bit-identical coordinates and identical REMARK values (only the
             run date and the step-folder name in the start path differ).
             (B) all 10 flexref models used seed = original + 20000 (checked in
             flexref_1.inp and in io.json; HADDOCK's clean step deletes the
             other .inp files, which I had grepped while running: 6, 7, 8 also
             +20000) and all 10 differ from the originals (max coord diff
             15-30 A, scores differ). Report: eval/platform_check.md.
             emref took 7.2 min wall on 10 cores vs 9.4 min on the original
             machine.
conclusion : hpce705 adds no machine component for emref; reseed proven.
             Launched the 32 baseline arms as 6 lanes x 10 cores
             (eval/lanes/lane*.txt: emref arms first, then flexref->end),
             jobs hpce705:2936431 2936490 2936557 2936620 2936700 2936768.
             Expected ~1.5-2 days.

## rigidbody — started 2026-12-14 23:50 (in parallel with the baseline)
Energy terms reimplemented in NumPy (src/.../rigidbody/gpu/{cnsio,energy_ref}.py)
and checked against the CNS binary on 20 dev-pair rigidbody models (same
coordinates): vdw identical to 4 decimals (Lorentz-Berthelot + the H/HA/HC
NBFIX of the OPLSX block), elec identical after using 332.0636 as the
Coulomb constant (rdie, eps 10, CNS switch 6.5-8.5), AIR identical
(sum-averaged r^-6, soft-square, scale 50). No try used yet.

## session 3 start — review of session 2's uncommitted rigidbody code — 2026-12-15 11:20
Checked baseline first: all 6 hpce705 lanes still running (rc=3), emref_only
arms finished rc=0, flexref->end arms in progress. Nothing to collect yet.
DECISIONS.md empty. Ledger reconciled.

Session 2 hit the plan usage limit at 00:21 mid-task, leaving three rigidbody
files uncommitted and unreviewed (flagged in HANDOFF). Reviewed and tested them
before any commit, as the handoff required:
- energy_ref.py (+grad funcs, inhibit_r2): re-ran the CNS energy probe
  (runs/rigidbody/dev/probe/cmp_energy.py, 20 dev-pair models). vdw/elec/air
  STILL match CNS exactly (vdw 4dp, elec r=1.0 to ~5e-6, air ~3dp) — session 2's
  additions did not disturb the parity-confirmed terms.
- New grad funcs (nonbonded_grad, air_grad) + ZXCGR minimiser (zxcgr_ref.py) +
  protocol_ref.py: self-consistency tested (runs/rigidbody/dev/gradcheck.py,
  gitignored). nonbonded_grad energies bit-identical to nonbonded; analytic
  gradients match central finite differences (vdw ~7e-7, elec/air ~5e-10);
  ZXCGR converges on a quadratic (14 calls) and Rosenbrock (76 calls -> (1,1)).
  So the math is self-consistent and the minimiser works on standard problems.
- NOT YET VERIFIED: that protocol_ref.py reproduces CNS `minimize rigid`
  pose-by-pose. CNS's minimiser source is unavailable; our ZXCGR is an
  approximation of the published Powell routine. That protocol-vs-CNS parity is
  the real rigidbody Gate 1 and is the next piece of work.

Note on this commit's extra files: the working tree also carried human-made,
pre-session changes to gpu_agent/bin/run_agent.sh (frozen bin/*) and
gpu_agent/README.md dated 10:06-10:07 today — the driver's new plan-usage-limit
handling, re-approved (approvals.json updated, no STOP). I did not author or
alter them; commit.sh uses `git add -A` so they ride along in this commit. Left
exactly as found, per rule 3 (never edit a frozen file).
