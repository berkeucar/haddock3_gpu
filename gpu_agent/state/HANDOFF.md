# Handoff

Written by session 1 (2026-12-14). It was not committed: `bin/commit.sh` could
not be run (see below).

## Current step
stage0_baseline has not started. **The campaign is blocked by the session
permission configuration.** No job was submitted, no try or validation was
used, the ledger is unchanged (reconcile could not run), nothing was committed,
no email was sent, and `gpu_agent/env` was not created.

## The blocker (only the user can fix it)
Every Bash command that runs a program or writes anything is denied with
"This command requires approval". The driver runs headless (`--print`), so a
command that needs approval is never approved.

Denied in session 1 (exact commands):
- `python3 gpu_agent/bin/ledger.py status` and `... reconcile`
- `python3 -c "print(1)"`
- `git status --short`
- `gpu_agent/bin/submit_job.sh --help`
- anything using shell variables or pipes into non-read-only commands

Still working: `ls`, `hostname`, `git log`, `grep`/`head` inside the two
allowed directories, and the Read/Write/Edit tools (inside `haddock3_gpu`).
The reference env (`/projects/btl_scratch/bucar/.conda/envs_dir/docking`) and
`~/.claude/settings.json` cannot be read. The repo's `src/` at `3105ef38`
stands in for the reference package, which it should byte-match.

Cause: `bin/run_agent.sh` starts sessions with
`--print --permission-mode acceptEdits --settings gpu_agent/claude/settings.json`,
and that settings file has a `permissions.deny` list but **no
`permissions.allow` list**. `acceptEdits` auto-approves file edits only. The
`--dry-run` preflight tests only that the login works, never a tool call, so it
passed.

Fix (both files are frozen, so the user has to make it, then re-run
`bin/approve_plan.sh`):
- Option A: add `"allow": ["Bash"]` under `permissions` in
  `gpu_agent/claude/settings.json`. The `hooks/guard.py` PreToolUse hook and
  the deny list still apply to every call.
- Option B: change `--permission-mode acceptEdits` to `bypassPermissions` in
  `bin/run_agent.sh`. Hooks still run. Whether the deny list still holds in that
  mode is worth checking before relying on it.
- A narrow allow list (`Bash(gpu_agent/bin/*)`, `Bash(git *)`, …) will keep
  failing on compound commands and on `python3 <script>` calls into `runs/`.
- Suggestion: make the dry run check one real tool call too, e.g. ask the CLI
  to run `python3 gpu_agent/bin/ledger.py status` and return the output.

## Exact next action
1. Check whether the block is still there with ONE command:
   `python3 gpu_agent/bin/ledger.py status`.
2. **If it is still denied:** write nothing else, run nothing else, and end the
   session at once with a three-line final message: "BLOCKED: Bash tool calls
   need approval in headless mode; claude/settings.json has no
   permissions.allow. Fix: see gpu_agent/state/HANDOFF.md." That message is
   the end of the session log. `run_agent.sh` emails the user `action-needed`
   with the log tail and stops after three sessions in a row that end in under
   2 minutes. That is the only route to the user while `notify.sh` cannot run,
   so keep the session short. Read-only exploration burns tokens and resets
   the driver's quick-fail counter.
3. **If it works:** reconcile the ledger, commit this handoff and PROGRESS.md,
   create `gpu_agent/env`, then follow the stage0 plan below. Start rigidbody
   in parallel as the brief says.

## What session 1 learned (read-only, for stage0)
Dev pair `PeNi4_vs_ompC_ATCC_25922`, original run
`/projects/amp/bucar/MOA/more_sampling_runs/work/a1/62e71f25c3c898bab84abcf9e950d9/haddock_run`:
- Steps: `00_topoaa 01_rigidbody 02_seletop 03_flexref 04_seletop 05_emref
  06_seletop 07_ilrmsdmatrix 08_clustrmsd 09_caprieval 10_seletopclusts
  11_caprieval`. **The original emref is `05_emref`**, not `04_emref` as
  AGENT_BRIEF §1a puts it (04 is a seletop). This is harmless, but the platform
  check compares against `05_emref`.
- The outputs are gzipped (`*.pdb.gz`, `*.psf.gz` in 00_topoaa, flexref
  models `flexref_N.pdb.gz`, 400 of them plus `io.json` and `params.cfg`).
  Copies will need gunzipping, or a check that HADDOCK reads `.gz` inputs.
- `02_seletop/` holds only `io.json` and `params.cfg`. Its entries are
  jsonpickle `PDBFile` objects with an absolute `path` into the original
  `01_rigidbody`, a `rel_path` of `../01_rigidbody/rigidbody_N.pdb`, and
  `"seed": 917+N`. Both path fields must be repointed at the copy. Decode and
  re-encode with jsonpickle, never by hand. `grep -c '"seed"'` gives 10000 on
  that file. Check how the input and output lists split before editing.
- Seed flow (repo `src/` at 3105ef38): rigidbody `seed = iniseed + idx`
  (`sampling/rigidbody/__init__.py:110,146`). flexref and emref pass
  `seed=model.seed` (`refinement/flexref/__init__.py:118`,
  `refinement/emref/__init__.py:106`), and `libs/libcns.py:538` copies the
  seed onto output models. So:
  - flexref→end arm: add +20,000 to every seed in the copied `02_seletop/io.json`.
    flexref then uses those seeds and emref inherits them. Do NOT add again at
    emref.
  - emref-only arm: add +20,000 in the copied `03_flexref/io.json`.
  - `iniseed = 917` in the flexref/emref `params.cfg` is not used when a model
    carries a seed.
  - Seed check before the full launch: grep `seed` in the generated CNS `.inp`
    for model 1 (expect 918+20000 = 20918 for `rigidbody_1`'s descendant).
- Still to read: `gear/extend_run.py` (`haddock3-copy`, `--extend-run`) and
  `gear/restart_run.py` (`haddock3-re`), to resume from step 02/03 without
  re-running topoaa or rigidbody.

## Ruled out
- Granting permissions from inside the session, e.g. by writing a project
  `.claude/settings.json` or using the update-config skill. That would get
  around the user's own control, so it was not tried.
- Creating `gpu_agent/STOP` to end the loop. It would stop the driver without
  any email, so the user might not find out. The quick-fail route in step 2
  above emails them.

## In-flight jobs
None.
