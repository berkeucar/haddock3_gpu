# HADDOCK GPU campaign

Codex is the sole controller on `gpu-dev`. Current work is limited to
operator-authorized offline maintenance. The campaign is paused. Keep
`gpu_agent/STOP` in place until the operator explicitly resumes. Never start
another Claude driver, schedule automatic retries, or send material to a
second provider.

## Before working

- Read `gpu_agent/state/HANDOFF.md`, `state/DECISIONS.md`, the current
  `state/ledger.json` and recent `state/PROGRESS.md` under `gpu_agent/`.
  Inspect the working tree before editing. Preserve unfinished and untracked
  work. Handoff commands describe future work and do not authorize execution.
- Follow `gpu_agent/AGENT_BRIEF.md`, `PRIORITY.md` and `STATS_PLAN.md` for
  campaign rules. The driver verifies the hashes of `main:CLAUDE.md` and
  `main:AI-POLICY.md` and supplies the verified texts. For offline controller
  maintenance, read them from the local `main` branch via Git.
  Never create or edit CLAUDE.md here. The Codex operating procedure in
  `gpu_agent/README.md` supersedes Claude-specific launch, context, Git and
  handoff instructions in the brief.
- Keep the reference data, other projects, environments and unrelated
  processes untouched. Never tune on validation data, change thresholds,
  overwrite verdicts, or promote a failed or blocked stage. Scientific
  acceptance and review of AI-written scientific code belong to the operator.

## CPU fidelity for every agent

Keep the CPU path the default. Reproduce the CPU/CNS procedure at `3105ef38`
as faithfully as possible, including its numerical behavior and scientific
meaning. Hardware and floating-point differences can prevent bit-for-bit
agreement. Identify, document and justify each unavoidable difference.
Stop and obtain human scientific review and explicit operator approval
before adopting any scientific deviation. Speed or apparently better scores
alone never justify a change to the reference procedure.

## Execution boundaries

- STOP, decisions and approval records belong to the operator. Never run
  `approve_plan.sh` or edit the manifest. Frozen infrastructure changes
  require explicit operator authorization and subsequent human reapproval.
- The supervised driver takes one local task. Source edits are confined to
  `src/`. Report results, uncertainties and remaining work in the final
  message. A task never grants job submission, cancellation, Git publication,
  email or permission to edit the campaign state. The operator handles those
  actions separately through the approved wrappers.
- Respect existing job limits and ledger history. Never start heavy work on
  the login host. Do not expose credentials or include model data in Git.
  For controller maintenance use isolated fixtures and offline tests described
  in `gpu_agent/README.md`.
