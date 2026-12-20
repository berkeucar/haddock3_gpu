# HADDOCK GPU campaign operator guide

Codex is the controller on `gpu-dev`. The migration covers the handover and
a supervised single-task driver. No unattended loop, scheduled retries, live
cluster work, provider fallback, or automatic publication is enabled.

## Migration checkpoint

The Claude driver exited normally on December 17, 2026. Its last source
revision is `4e3bf5d5` and its handoff commit is `5ff72e57`. All 35 jobs had
recorded results. The previous usage file has a small post-commit update.
Leave it intact. The CPU baseline, reference version `3105ef38`, compute
budgets, statistical thresholds and existing verdicts are unchanged.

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
```

The inventory command prints the proposed hashes without writing an approval.
The dry run prints a ledger snapshot and reports startup blockers. Exit 2 is
expected while STOP is present or approval is pending. Neither command contacts
a model, SSH, mail or the scheduler. The tests use disposable repositories,
a fake CLI and a simulated scheduler. They exercise generated argument handling
with a dummy program. They do not exercise live login, billing or GPU work.

## Human controls

- Review the migration diff including new files. Compare the scientific
  files with the previous hashes in `state/approvals.json`. The approved
  plan lists `em_lrmsd_median` as primary and the evaluator currently omits
  it. Keep this open for human review before any emref acceptance.
- Only the operator may run `gpu_agent/bin/approve_plan.sh "reason for approval"`
  after reviewing the exact changes. The inventory in `hooks/guard.py` requires
  the root `AGENTS.md`, this guide, campaign rules, timing inputs, evaluation
  scripts, panels, wrappers, hooks, and both providers' instruction files.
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
`finish` and `can-submit`. The operator can still reconcile submitted work.
A job ID and its execution result can each be recorded only once. Both success
and failure require terminal accounting. Conflicting start and elapsed times
leave the job unresolved and cannot restore a budget slot.
Job success never promotes a stage. If a ledger or stage record is missing,
recover the original history before proceeding.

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
