# HADDOCK GPU campaign operator guide

Codex is the controller on `gpu-dev`. The migration covers the handover and
a supervised single-task driver. No unattended loop, scheduled retries, live
cluster work, provider fallback, or automatic publication is enabled.

## Migration checkpoint

The Claude driver exited normally on December 17, 2026. Its last source
revision is `4e3bf5d5` and its handoff commit is `5ff72e57`. All 35 jobs had
recorded results. The previous usage file has a small post-commit update.
Leave it intact. Preserve the CPU baseline, reference version `3105ef38`,
historical budgets and verdicts. Phase 1B-E adds a separate flexref
development budget and a revision-specific memory limit described below.

The operator's STOP is still present. It was already tracked by Git at the
handoff. A fresh checkout of that commit is paused too. Reapproving a
manifest never clears STOP. Only the operator can authorize resumption.

## CPU fidelity and human review

Every agent must reproduce the CPU/CNS procedure at `3105ef38` as faithfully
as possible. Keep the CPU path the default. Preserve the reference procedure,
numerical behavior and scientific meaning even where hardware prevents
bit-for-bit agreement. Speed or apparently better scores alone never
justify a protocol change.

For each scientific review, identify the reference behavior and evidence of
agreement. Document and justify unavoidable differences and their expected
impact. Escalate any scientific deviation for human review and obtain explicit
operator approval before adoption. Distinguish a job's execution result, the
evaluator's verdict and the operator's scientific acceptance.

## Offline checks

From the repository root, inspect the paused installation with

```bash
python3 -IB gpu_agent/hooks/guard.py --inventory
gpu_agent/bin/run_agent.sh --dry-run
python3 -IB gpu_agent/tests/test_takeover.py -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -IB gpu_agent/tests/test_validation.py -v
```

The inventory command prints the proposed hashes without writing an approval.
The dry run prints a ledger snapshot and reports startup blockers. Exit 2 is
expected while STOP is present or approval is pending. Neither command contacts
a model, SSH, mail or the scheduler. The tests use disposable repositories,
a fake CLI and a simulated scheduler. The validation tests use NumPy, pandas
and SciPy with synthetic data. They cover both a simulated batch and the real
evaluator. They do not exercise live login, billing, the scheduler or GPU work.

## Human controls

- Review the migration diff including new files. Compare the scientific
  files with the previous hashes in `state/approvals.json`. The proposed
  evaluator treats `em_lrmsd_median` as a level metric. The four emref
  primaries comprise three level metrics and one distance metric. Review the
  metric family mapping as well. The earlier substring lookup mistook
  `paired_dscore` for AIR energy because `paired` contains `air`. Paired
  score differences now use the score tolerance and noise alarm in §4.
  The statistical thresholds are unchanged. Historical verdicts stand.
- Only the operator may run `gpu_agent/bin/approve_plan.sh "reason for approval"`
  after reviewing the exact changes. The inventory in `hooks/guard.py` requires
  the root `AGENTS.md`, this guide, campaign rules, timing inputs, evaluation
  scripts, the parity worker and shared model reader, panels, wrappers,
  hooks, both providers' instruction files, the flexref and emref
  validation scripts, their attempt and revision checks and the shared
  `runs/stage0_baseline/eval/scripts/prep_arm.py` preparation script.
  Missing files, symlinks and unexpected files in the protected control
  directories prevent renewal. Update the explicit inventory when intentionally
  adding a protected file. A complete inventory is required before the operator
  script can replace the prior record.
- Approval of controller files and authorization to resume are separate.
  Leave STOP in place during migration. If a later session needs to pause,
  create `gpu_agent/STOP`. A running task is asked to stop at its next check.
  The controller checks it at session boundaries and the submission wrapper
  checks it before starting jobs. It does not cancel jobs or kill processes.
- `state/DECISIONS.md` is reserved for the operator. Preserve the original
  stage verdict even after a human decision. Any future authorized revision
  needs a separate record that retains the earlier verdict and budget usage.

## Ledger safeguards

Only the next pending stage in the configured order can start. Stages run
one at a time. A stage can finish once, from active, after all submitted jobs
have a result or a documented refund. Passed, failed, blocked and skipped
are final. Never restart or replace an earlier stage to record a new decision.
In particular, rigidbody stays failed and flexref stays blocked.

While STOP is present or approval is pending, the ledger refuses `start`,
`start-revision`, `resume`, `finish` and `can-submit`. The operator can still
reconcile submitted work.
A job ID and its execution result can each be recorded only once. Both success
and failure require terminal accounting. Conflicting start and elapsed times
leave the job unresolved and cannot restore a budget slot.
Job success never promotes a stage. If a ledger or stage record is missing,
recover the original history before proceeding.

## Phase 1B-E flexref revision

This infrastructure is dormant. Keep STOP in place pending independent
scientific review, operator review of the frozen files, manifest renewal and
explicit authorization to resume. Development and held-out validation each
need their own operator authorization. Never tune on held-out data.

- Only after resumption may the operator use `ledger.py start-revision flexref_v2`.
  It requires the blocked predecessor, active emref and no unresolved jobs.
  This one-time transition pauses emref and creates a separate ledger row.
  Closing the revision leaves emref paused. Only an explicit operator
  `ledger.py resume emref` after closure returns it to active.
- Use `flexref_v2` for the ledger, submission wrapper and run directories.
  Use `flexref` for the scientific module, collector and evaluator. Keep
  all prior evidence under `runs/flexref/` intact. The revision gets 12 new
  development tries of 30 minutes each. The predecessor's 10 spent and
  2 unused tries remain with it. Both revisions share three validation
  slots. Slot 1 was spent. The next validation would use slot 2.
- Resolve each revision job before submitting another. The last development
  try must produce one fresh `parity.csv` in its own run directory for both
  development pairs. Use the committed source recorded for that try.
  The evaluator writes Gate 1 once to `runs/flexref_v2/eval/try_NNN/`.
  A matching PASS, unchanged table and clean matching Git source tree
  are required before submission and throughout validation.
- For a separately authorized validation, pass `bash` and the absolute path
  to `runs/flexref/eval/scripts/fr_validation.sh` as the two job arguments.
  The worker extracts the recorded Git source tree. The first charged
  validation closes development. A failed execution can only be retried
  with separate authorization, the same candidate and an available slot.
  A successful execution closes submissions even if Gate 2 or 3 fails.
- The revision's Gate 2 peak memory ceiling is 48 decimal GB per device
  (45,776 whole MiB). Choose a device with sufficient headroom. The gate
  checks sampled usage and does not change the allocator, Slurm host RAM,
  GPU selection, speedup, utilization or scientific thresholds.

## Phase 1B-G evidence requirements

These checks are dormant. STOP remains in place. The operator must review
the scientific changes, reapprove the frozen inventory and authorize any
resumption. Review the shared restraint selector's effect on emref separately
before using that candidate. The earlier performance-only handoff and
stage-level parity result cannot authorize it.

- After separate development authorization, reserve one ordinary development
  try with one GPU and the single argument `parity` after the wrapper's
  `--` separator. This applies to `flexref_v2` and `emref`. It consumes a
  try from the corresponding budget. Other debugging commands remain
  available but cannot supply Gate 1.
- The protected worker uses the recorded source archive and both development
  pairs. Preserve the entire try directory, including inputs, device record,
  individual tables, combined `parity.csv`, `parity_complete.json` and
  allocation metadata. After confirmed scheduler completion, recording
  execution success verifies the receipt and stores its digest in that job.
- Evaluate the latest try's table once, using the scientific module name
  and `runs/<stage>/eval/try_NNN/`. Gate 1 uses 5 Å² for buried surface
  area. An undefined Pearson correlation fails the gate. A matching PASS
  is required before requesting any separately authorized validation.
  The frozen evaluator records each new report's JSON digest in the
  corresponding job under `gate_reports`. A missing or altered report
  cannot authorize downstream work. Do not delete or regenerate reports.
- Both validation wrappers require the matching source archive, the same
  development receipt and their own approved script. Use `bash` and the
  absolute script path as the only two arguments. A successful job never
  changes a stage verdict automatically.

## Validation evidence after authorization

1. The submission wrapper creates a new run directory and records it with
   the job ID. Both validation workers report individual exit codes.
   Each of the 16 pairs must have 400 distinct prepared inputs and matching
   fresh outputs before `complete.json` can be written. Both workers check
   GPU logs, input identities, seeds, score, AIR energy, the complete CA
   inventory against the prepared input, and the output END marker.
   The collector checks all three arms before taking their common starts.
   Keep partial runs for diagnosis.
2. The operator checks the job and reconciles accounting before recording
   success. The wait helper exits 0 for confirmed zero-exit completion,
   1 for failure, 2 for unknown status and 3 for a job still in progress.
   Missing or conflicting records need investigation. Never infer success
   or a refund from an unavailable scheduler.
3. The operator uses `bash em_val_post.sh` in `runs/emref/eval/scripts/`
   or `bash fr_val_post.sh` in `runs/flexref/eval/scripts/` with the absolute
   run directory after authorization. Post-processing requires
   the latest matching allocation and reconciled completion. Collection uses
   a fresh `.collecting/` directory. For 1 Hz monitoring, reject duplicate
   windows, invalid samples or gaps of two seconds or more in the module
   window for an assigned device. Both tables must pass structural checks
   before publication. A partial collection leaves diagnostic files and no
   verified inputs. Do not reuse or overwrite an old attempt.
4. `validated_inputs.json` binds both table hashes to the job and attempt
   number. The ledger checks and retains this evidence at execution success.
   Record execution success before evaluating either refinement stage.
   The evaluator checks the evidence again before each authorized gate. Use
   `perf_input.csv` and `metrics/pairs_<module>.csv` from that run in gate order.
   A parity PASS is required before performance. Statistics requires a
   performance PASS for the same inputs. Each gate writes once to the numbered
   directory under `runs/emref/eval/` or `runs/flexref_v2/eval/`, for example
   `validation_002/` for attempt 2. Recording a pass requires the parity PASS
   and matching PASS reports for both gates from the latest successful
   execution. Never repeat a gate to obtain a different verdict. A REVIEW
   outcome requires a human decision.

## Supervised operation after authorization

The launcher requires the configured checkout, branch `gpu-dev`, matching
manifest, no STOP, no jobs awaiting reconciliation and a clean `src/`.
It takes one explicit task per invocation. A bare invocation never starts
a worker. An example after authorization is

```bash
gpu_agent/bin/run_agent.sh --task "Review the local Python imports and summarize risks."
```

The driver uses the local Codex CLI and its separate login. It reads both
policy blobs from one revision of the local `main` branch. The manifest entries
`main:CLAUDE.md` and `main:AI-POLICY.md` pin their exact contents. A missing
branch, missing policy, or changed policy blocks the session. Unrelated changes
on `main` do not affect approval. The driver supplies the verified policies,
handoff, ledger summary and decisions as context. The CLI permission profile allows
source edits under `src/`, keeps campaign state read-only, and disables
command network access. It hides Git metadata, the agent environment,
configuration and logs from shell tools. The old Claude shell hook is not
a Codex enforcement mechanism. No Claude token or shared provider login
is needed. The Claude-specific settings in `config.env` are unused.

The controller takes a single-writer lock. Session events, stderr and the
final handoff are stored privately in `logs/codex_*/`. Check the final
`result.md` and source diff before another task. Failures leave edits and
logs in place. A failed session is never retried automatically. Human or
supervised controller maintenance can update `state/HANDOFF.md` and
`state/PROGRESS.md` after review.

Codex usage is recorded in `state/codex_usage.json` from completed turns.
New tokens are input minus cached input plus output. The optional campaign
budget includes prior Claude usage in `state/token_usage.json`. Zero disables
the limit. The check runs between sessions. A completed-turn report cannot
provide a live context percentage or remaining subscription quota.

The operator commit helper requires a clean index and explicitly named files.
It makes a local commit with Codex attribution. Add `--push` before the
subject only when publishing to `origin gpu-dev` is authorized.

```bash
gpu_agent/bin/commit.sh "Update the handoff" -- gpu_agent/state/HANDOFF.md
```

The existing ledger, notification and job wrappers remain separate operator
tools. The submission wrapper treats each argument after `--` literally.
It checks the original arguments and referenced input files for held-out
names before generating the job script. The model session has no automatic
access to the wrappers outside its sandbox.
See [the brief](AGENT_BRIEF.md) and [the statistical plan](STATS_PLAN.md)
for the original campaign rules.

## Recover the Claude handover

The host-local, Git-ignored checkpoint is `gpu_agent/logs/takeover-5ff72e57/`.
Keep it private. It contains a complete Git bundle for `gpu-dev` and `main`,
the working and staged diffs, the pre-migration state and logs, and selected
development scripts and logs. Large run data and the environment remain
where they were. To verify without changing the checkout, run

```bash
(cd gpu_agent/logs/takeover-5ff72e57 && sha256sum -c SHA256SUMS)
git bundle verify gpu_agent/logs/takeover-5ff72e57/history.bundle
```

For recovery, clone the bundle's `gpu-dev` branch into a new private directory.
Extract `campaign.tar.gz` and `dev.tar.gz` there. The campaign archive already
includes the final usage update in `local.patch`. Do not apply it twice.
The previous launcher is available with
`git show 5ff72e57:gpu_agent/bin/run_agent.sh`. The archived configuration
names the original checkout, so never run a recovered driver against live
state. The helpers reject an unexpected physical root, configured campaign
directory or Git branch before using the configured paths. Keep the recovered
copy paused. The host-local `phase1.patch` is the initial migration draft.
Review the committed migration against `5ff72e57` for the follow-up fixes.
