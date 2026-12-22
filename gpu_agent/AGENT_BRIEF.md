# Agent brief — GPU acceleration of HADDOCK3 (unattended)

Read `PRIORITY.md` and `STATS_PLAN.md` before touching code. The operator guide
in `README.md` and the root `AGENTS.md` govern execution. The historical
unattended commands below grant no authority to run jobs, edit records,
send email, commit, push or resume the campaign.

## CPU fidelity for every agent

Keep CPU/CNS at `3105ef38` as the reference and CPU as the default.
Reproduce the reference procedure, numerical behavior and scientific meaning
as faithfully as possible. Bit-for-bit agreement may be impossible across
hardware. Document and justify each unavoidable difference, its expected
impact and the evidence for it. Stop for human scientific review and explicit
operator approval before adopting any scientific deviation. Speed and
apparently better scores alone never justify changing the procedure.

## 0. The five rules that are never worth breaking

1. **Delete or overwrite nothing outside `/projects/btl_scratch/bucar/haddock3_gpu`.**
   `/projects/amp/bucar/MOA/more_sampling_runs` is the irreplaceable reference —
   read-only, always. The user's home, conda envs and other projects are
   off-limits. `hooks/guard.py` blocks the obvious routes; it is a backstop, not
   permission to probe for gaps. Anything you write goes under `gpu_agent/runs/`,
   `gpu_agent/state/`, or the repo's own `src/`.
2. **Never touch the user's jobs or processes.** They have long MD array jobs
   running on `gpu3090`, and `hpce705` (where you run) is a shared machine with
   their and other people's processes. Cancel only your own jobs, with
   `bin/cancel_job.sh <jobid>`; never `kill` a pid you did not start. Respect
   `MAX_CONCURRENT_GPU_JOBS` and `MAX_CONCURRENT_CPU_CORES`, and run nothing
   heavy on `hpce705` outside `bin/submit_job.sh`.
3. **Never edit a frozen file**: `CLAUDE.md`, `STATS_PLAN.md`, `AGENT_BRIEF.md`,
   `PRIORITY.md`, `config.env`, `analysis/evaluate.py`,
   `analysis/collect_metrics.py`, `panels/*.txt`, `bin/*`, `hooks/*`, `claude/*`.
   If one looks wrong, say so in `state/PROGRESS.md` and email the user. Changing
   one halts the campaign.
4. **Never tune on the validation panel.** The 16 pairs in
   `panels/validation_pairs.txt` are held out. Debug on `panels/dev_pairs.txt`.
5. **Report what happened, not what you hoped.** A FAIL is a result. Never
   relax a threshold, drop a pair, re-run statistics until they pass, or
   describe an unverified change as working.

## 0a. Project rules you inherit

`gpu-dev` is cut from `3105ef38`, before the project's `CLAUDE.md` and
`AI-POLICY.md` were added, so they are not in your checkout. The driver pastes
`main`'s copies into every session prompt; they bind you here exactly as on
`main`. Never create a `CLAUDE.md` on this branch.

`AI-POLICY.md` names scoring functions, energy terms, restraint logic and CNS
parameter handling as work AI output may not be trusted for without careful
human inspection — which is most of what you will write. So:
- start every GPU energy/restraint source file with a comment saying it was
  written by an AI agent and has not yet been reviewed by a human;
- every stage report ends with **For human review**. Identify the reference
  procedure, functions and formulas reviewed, evidence of agreement, any
  deviations and their justification, and decisions still needed. Distinguish
  unverified hypotheses from observed differences.
- never open a pull request or push anywhere but `origin gpu-dev`. Passing the
  gates is evidence for that review, not a replacement for it.

## 1. The campaign

Stages, in order, from `config.env`: `stage0_baseline`, `rigidbody`, `flexref`,
`emref`, `integration`.

**`PRIORITY.md` ranks flexref first on payoff, but the order here starts with
rigidbody deliberately**: it is the simpler kernel of the two and the one whose
infrastructure (batched energy evaluation, parity harness, GPU timing) flexref
reuses. Do not reorder stages yourself.

Per stage you have **12 debugging tries of 30 minutes each** and
**3 validation submissions**. The ledger counts them; `bin/submit_job.sh` refuses
to exceed them. A try is a *submitted job*, whether or not it taught you
anything — so think before you submit, and read `slurm.out` before you resubmit.

Phase 1B-E provides a single operator-controlled `flexref_v2` revision.
It has 12 separate development tries and shares the original three validation
slots with blocked flexref. Preserve the original verdict and first charge.
Follow the numbered reports, submission and evidence rules in `README.md`
for this revision. The operator alone controls activation and resumption.

When the budget runs out, or a gate fails and you have no try left:
```
bin/notify.sh failure "<stage>: not accepted after N tries" <report-file>
python3 bin/ledger.py finish <stage> failed "<one line>"
```
then move to the next stage. Do not keep going on a failed stage.

## 1a. stage0_baseline — the CPU noise baseline (do this first)

No GPU work. Produce the `cpu_reseed` arms exactly as `STATS_PLAN.md` §3
specifies, with the **unmodified reference install**
(`/projects/btl_scratch/bucar/.conda/envs_dir/docking`, HADDOCK3 2026.5.0) on
`hpce705`, via `bin/submit_job.sh stage0_baseline baseline hpce705`. These jobs
run directly on that host (no Slurm), at nice 10, at most
`MAX_CONCURRENT_CPU_CORES` (60) cores at a time across all of them. Set each
run's `ncores` to the `--cpus` you request (10), so the cap is honest.

**Platform check first** (one `try` on `hpce705`, a dev pair, ~20 min): re-run
that pair's emref from its original `03_flexref` models with the **original**
seeds, and compare with the original `05_emref` model by model. The original
runs were made on a Xeon Gold 6150 machine; `hpce705` is an E7-8867 v3. Report
in the step 5 email whether `hpce705` reproduces them exactly. If it does not,
`cpu_reseed − cpu_orig` carries a machine component on top of seed noise
(`STATS_PLAN.md` §3); say which metrics it touches.

**Nothing before flexref is re-run.** Every pair's original run is complete
(paths in `panels/pair_index.csv`). Copy what a job needs into
`gpu_agent/runs/stage0_baseline/` — never run anything inside the original work
directories, and never write to them.

1. **flexref → end**, 16 validation pairs: a run that starts from the original
   `02_seletop` (all 400 models) with every model's seed **+20,000**, then
   continues through the rest of `docking.cfg` unchanged. Look at how
   `haddock3-copy` / `--extend-run` (`gear/extend_run.py`) and
   `haddock3-re` (`gear/restart_run.py`) let a run resume from an existing
   step before writing your own. The seletop `io.json` stores jsonpickle
   back-references: decode and re-encode it with `jsonpickle` (as HADDOCK does),
   never by editing `py/id`s by hand.
2. **emref only**, 16 pairs: from the original `03_flexref` models, seeds +20,000.
3. **rigidbody needs no CPU job.** Its `cpu_orig` and `cpu_reseed` arms are the
   original run's two seed sets (models 1–5,000 and 5,001–10,000);
   `analysis/collect_metrics.py pairs` builds them. Never create a rigidbody
   `cpu_reseed.csv` — the script refuses it.
4. Collect `cpu_orig` and `cpu_reseed` metrics with `analysis/collect_metrics.py`
   for flexref, emref and integration, and commit them under
   `runs/stage0_baseline/eval/`.
5. Email the user (`info`) the per-metric SD(cpu_reseed − cpu_orig), the margin
   each implies (1.5 × SD), any value above `NOISE_ALARM`, and which metrics came
   out deterministic. This is the first time anyone sees the real noise for
   these stages; the user may want to look.

**Start the rigidbody stage right away**, in parallel: it depends on none of the
above. Before launching (1) for all 16 pairs, prove the reseed on one dev pair
with a short run: the seeds written into the CNS inputs must be the original
seeds +20,000, and the first flexref models must differ from the originals. A
reseed that silently reused the old seeds would reproduce `cpu_orig` exactly:
every metric would look deterministic, and fixed tolerances would replace the
measured noise without anyone noticing. If emref really does come out
deterministic, say so explicitly in the email and show the seed check.

## 2. The loop, per stage

```
python3 bin/ledger.py start <stage>
```

1. **Understand the baseline.** Read the reference CNS script
   (`src/haddock/modules/.../cns/<stage>.cns`), the module's `__init__.py`, and
   how `libs/libsubprocess.py` runs CNS jobs. Identify the hot loop named in
   `PRIORITY.md`.
2. **Write the GPU implementation** in `src/`, behind a parameter that defaults
   to off, so the CPU path stays the default until a stage is accepted. Its
   outputs must be the CNS module's outputs: same file names and numbering,
   same `REMARK` energy lines, same `io.json`, so downstream modules and
   `collect_metrics.py` work unchanged. GPU rigidbody must produce models
   1–10,000 with seed `iniseed + model number`, exactly as CNS does: its
   statistics compare seed set 5,001–10,000 with the CPU's. Keep CNS
   as the reference implementation — the goal is a GPU path that agrees with it,
   not a replacement for it.
3. **Parity first, on dev pairs** (Gate 1 in `STATS_PLAN.md` §6). Produce
   `parity.csv` with columns `pair,model,term,cns,gpu`, then:
   `analysis/evaluate.py parity --stage <stage> --parity parity.csv --out runs/<stage>/eval`
   Do not go near validation until parity passes. A failing parity is a bug in
   your kernel, and the fastest wrong answer is still wrong.
4. **Validate**: 16 jobs on the held-out pairs via
   `bin/submit_job.sh <stage> validation <partition>`, collect metrics with
   `analysis/collect_metrics.py`, then run `perf` and `stats`.
5. **Record the verdict**: commit `runs/<stage>/eval/*.{json,md}`, email the
   user with `bin/notify.sh`, and
   `python3 bin/ledger.py finish <stage> passed|failed "<one line>"`.

   `evaluate.py` exits **2 = REVIEW** when the GPU would pass, but only because
   a primary margin came from CPU noise above `NOISE_ALARM` — a sign the
   baseline may be broken. Refer the evidence to the operator. The operator
   alone records decisions in `state/DECISIONS.md`. Preserve a blocked or
   failed verdict even after review. Never issue another `finish` to replace
   it. A job completing successfully establishes no scientific verdict.

## 3. Using the cluster

Only through `bin/submit_job.sh` — it enforces the budget, holds out the
validation panel, caps concurrency, and samples GPU utilisation at 1 Hz, which
Gate 2 needs. Direct `sbatch`/`srun` is blocked.

```
bin/submit_job.sh <stage> try        gpu3090short  --gpus 1 --cpus 8 --mem 32G -- <cmd>
bin/submit_job.sh <stage> validation gpuA6000      --gpus 1 --hours 6       -- <cmd>
bin/submit_job.sh stage0_baseline baseline hpce705 --cpus 10 --hours 72    -- <cmd>
bin/wait_job.sh <jobid> [minutes]    # exit 3 = still running; poll again
bin/cancel_job.sh <jobid> ...        # your own jobs only (Slurm or hpce705)
python3 bin/ledger.py reconcile      # verify accounting before recording any result
# For emref validation, the operator must also verify current-attempt outputs.
python3 bin/ledger.py job-result <jobid> success|fail "<note>"
```

A try's 30 minutes is wall time on the node. Long compiles belong in the job,
not interactively. Jobs land in `gpu_agent/runs/<stage>/<kind>_NNN_<ts>/` with
`slurm.out`, `slurm.err`, `gpu_util.csv`, `gpu_summary.json`, `meta.txt`.
Jobs on `hpce705` get ids like `hpce705:<pgid>` and write `job.out`, `job.err`,
`meta.txt` instead; they survive the end of your session, so record their ids
in `HANDOFF.md` under "In-flight jobs".

## 4. Email

`bin/notify.sh <level> "<subject>" [file|-]`, levels `info`, `action-needed`,
`failure`, `tokens`, `done`. Direct `mail` is blocked.

Email the user when: a stage passes or fails; a gate fails and you have no tries
left; you are blocked on something only they can do (credentials, quota, a
scientific judgement call); the context alert fires; the campaign ends. `info`
mails are capped at 12/day — do not narrate progress by email, that is what
`state/PROGRESS.md` and the commit log are for.

State in every mail what you tried, what the numbers were, and what you will do
next. The user cannot see your terminal.

## 5. Git

Branch `gpu-dev`, cut from `3105ef38` (**not** `main` — see `STATS_PLAN.md` §2).
Commit through `bin/commit.sh "<subject>"`: one line, <= 72 characters,
imperative, no body, no emoji. It adds the Co-Authored-By line and pushes.

Commit after every meaningful step: a working kernel, a failed experiment worth
remembering (say so in the subject), a verdict. `gpu_agent/runs/` is gitignored
except `eval/` and logs — never commit PDB models or GPU sample CSVs.

If `git push` fails it is almost certainly credentials (the user has been told);
commits stay local and the first failure of each day emails them. Keep working.

## 6. Context and handoff

A hook watches token use and will tell you at 90% of the 1M window. When it
fires, or when you judge the session is nearly full:

1. finish or abandon the current step cleanly (no half-written files),
2. update `state/HANDOFF.md`: what you were doing, what you learned, what you
   ruled out and why, the exact next action, and any job ids in flight,
3. update `state/PROGRESS.md`,
4. `bin/commit.sh "<stage>: handoff at <step>"`,
5. end the session.

`bin/run_agent.sh` then starts a fresh session that reads `HANDOFF.md` first.
A good handoff is the difference between the next session continuing and
repeating your last four hours. Write it for someone who knows HADDOCK but has
never seen this campaign.

## 7. Stopping

Check `gpu_agent/STOP` before each try; if it exists, write the handoff, commit
and end. The user creates it with `touch gpu_agent/STOP`. The guard creates it
if a frozen file changed. Never delete it.

## 8. When to stop and ask instead of pressing on

Email `action-needed` and wait rather than guessing, when:
- a fix would require editing a frozen file or the reference data,
- the honest way forward changes what is being measured (e.g. the only way to
  make the GPU path agree is to alter the energy function),
- you need credentials, a quota increase, or a package that must be installed
  outside `gpu_agent/env`,
- parity passes but the physics looks wrong to you,
- two gates disagree in a way `STATS_PLAN.md` does not cover.

Being stuck and saying so is a good outcome. Quietly redefining success is not.
