# Handoff

## 2026-12-23 — flexref_v2 offline Phases A and B, operator review pending

Validation 3 remains paused. Job `9987046` remains failed, development
is closed for this revision and no job is outstanding. The candidate
source is unchanged from `0374885c`. Keep the last shared validation
slot unused pending a separate operator decision.

- [Phase A evidence](../runs/flexref_v2/eval/SOLVER_DIAGNOSTICS.md)
  at `d760c4eb` shows that the pinned CNS binary can abort on a zero
  determinant while returning status zero. Full-rank synthetic and
  archived development controls agreed within the existing diagnostic
  limits. There is no diagnosis of the failed held-out rows. The
  observer runs outside the scientific source. GPU replay is untested.
- Phase B at `a7841118` changes the shared frozen
  [preparer](../runs/stage0_baseline/eval/scripts/prep_arm.py).
  Review the [offline tests](../runs/flexref_v2/eval/scripts/t_preparation_offline.py)
  and the evidence in PROGRESS.md. A new file is published only after
  readback. The original access denial remains unexplained. A synthetic
  filesystem check on a compute node is outstanding.

The guard blocks on the preparer alone. Only the operator can renew
the approval manifest. Renewal grants no permission to submit work.
Do not change the solver, retry, access held-out data for debugging
or start a new revision without separate authorization.

## 2026-12-23 — validation 2 failures investigated offline

Validation 3 remains paused. No job is outstanding. No authorization
to change the candidate, frozen preparer, approval manifest, ledger,
or scientific protocol is implied. The earlier validation record below
still applies.

The [investigation](../runs/flexref_v2/eval/validation_002/INVESTIGATION.md)
locates the denied second write and documents a solver weakness with
synthetic evidence. An exactly redundant joint can pass Cholesky after
a translation. The three held-out traces cannot distinguish that issue
from other numerical failures. The reason for the access denial is
also unknown. Preserve job `9987046` and the source from `0374885c`.
Do not tune on failed examples. The operator retains the decision
about further investigation and the one remaining validation slot.

## 2026-12-23 — validation 2 failed during execution, awaiting operator review

Slurm job `9987046` failed and the ledger has been reconciled.
No job is outstanding. See the [validation 2 report](../runs/flexref_v2/eval/validation_002/REPORT.md).
Six commands returned zero, three hit the TAD solve check, one failed to
write local preparation metadata and six never started. No completion
receipt or verified gate inputs exist. Do not evaluate a subset.

Preserve the attempt in `runs/flexref_v2/validation_002_20261222-093355/`.
The approved candidate at `0374885c` matches the try 5 Gate 1 source.
One shared validation slot remains. Development on this revision is
closed. No retry, change of candidate, stage transition or emref
resumption is authorized. Earlier handoffs below are historical.

## 2026-12-22 — neighbor-list investigation complete, awaiting human review

No job is outstanding. Held-out validation stays paused. The three
registered development jobs finished and the ledger is reconciled.
Do not retry, run validation or promote the stage. Earlier handoffs
below describe prior checkpoints and are superseded.

- Try 3, job `9986711`, confirmed a missing in-cutoff pair.
- Try 4, job `9986771`, exercised the reviewed correction at `3466b1cc`.
  Both batches satisfied the 0.5 Å bound at all accepted force positions.
- Try 5, job `9986809`, supplied the fresh [Gate 1 PASS](../runs/flexref_v2/eval/try_005/parity.md).
  Preserve the raw inputs, reports and matching source tree
  `6cb2f199e046f86b652839c7090b87bbcf547f0f`.

Read the [development review](../runs/flexref_v2/eval/NEIGHBOR_REVIEW.md).
The operator must review the correction and separately authorize any
held-out work. Five of twelve revision tries have been used. One of
the three shared validation slots was used by the blocked predecessor.

## 2026-12-21 — flexref_v2 try 2 completed with a numerical alarm

The operator authorized one full dynamics development try. Slurm job
`9986646` uses the source tree from `ae22a209` and the development
runner from `c697c595`. Each of the two development pairs gets one GPU
and the first 64 original starts with unchanged seeds and all stages.
The retained run is `runs/flexref_v2/try_002_20261221-213139/`.
The previous handoffs below describe earlier checkpoints.

No job is outstanding. The ledger records execution success. Both pairs
completed, but eight neighbor-list checks exceeded the validity bound.
Read the [try 2 report](../runs/flexref_v2/eval/TRY_002_DYNAMICS.md).
Await operator review before further work. Do not retry, start validation
or resume emref. Ten development tries remain and validation slot 2 of 3
is unspent. Preserve the try 1 report. Eligibility now requires a new
authorized parity try after development is complete.

## 2026-12-21 — flexref_v2 try 1 passed Gate 1

The operator authorized `flexref_v2` development try 1 at `ae22a209`.
The manifest passed verification. STOP was removed in the live checkout.
The revision is active, emref is paused and the original flexref remains
blocked. Held-out validation still requires separate operator approval.
The older instructions below are historical, including the emref commands.

Slurm job **9986620** completed successfully. The live ledger records the
execution, verified input and [Gate 1 report](../runs/flexref_v2/eval/try_001/parity.json)
digest. No job is outstanding. Preserve the original try directory at
`runs/flexref_v2/try_001_20261221-205100/` together with the live ledger.
The published commits exclude the live ledger, approval record and local
STOP removal. Do not resubmit, regenerate the report or resume emref.

Gate 1 covers fixed-coordinate scoring. Full GPU dynamics, including
velocity reassignment, remain untested by this try. Await the operator's
decision on a development dynamics check before spending validation slot
2 of 3. There are 11 development tries left. A new debugging try would
require a subsequent fresh parity try as the latest evidence. The first
charged validation closes development. No additional job is authorized.

## Codex takeover, 2026-12-17 — PAUSED

The operator approved phases 0 and 1 only. Claude session 18 exited with
code 0 and its driver exited at 13:51:07 host time. Its final source revision
is `4e3bf5d5`, followed by the handoff at `5ff72e57`. The ledger accounted
for all 35 jobs. The Slurm campaign queue was empty at takeover. No new try,
validation or permission to run is implied by the notes below.

Keep STOP. The operator must review the controller migration and renew the
frozen manifest separately from resuming. The flexref decision remains open.
Before any emref acceptance, resolve the discrepancy between STATS_PLAN §5
and evaluate.py concerning `em_lrmsd_median`. No verdict or budget changed.
See `gpu_agent/README.md` for the offline checks and recovery procedure.

## Original Claude handoff, preserved for reference

Written 2026-12-17 ~13:55 (session 14). This session stopped because
`gpu_agent/STOP` appeared at 13:46. It is empty, and no frozen file changed
(git status clean apart from token_usage.json), so the user most likely created
it. **Do not delete STOP.** Start again only once it is gone.

Ledger: stage0_baseline PASSED, rigidbody FAILED, flexref **BLOCKED** (waiting
for the user's answer in DECISIONS.md, still empty at 13:25), **emref ACTIVE**:
tries 5/12, validations 1/3, integration pending.

## emref: where things stand
- Gate 1 parity PASSED earlier (try 3; 220 dev models, every term r=1.0).
- **Validation 1/3** (job 9981386) = FAIL, recorded:
  - 12/16 pairs ran clean. The 4 sltY pairs (6.4k atoms) died with CUDA OOM:
    a fixed batch of 200 did not fit at that size.
  - evaluate.py perf on the 12 pairs: speedup **2.26x** (needs 5x) FAIL;
    util 78.5% pass; memory 21.4 GiB pass.
  - Gate 3 was not computed. Frozen collect_metrics `pairs` crashes when arms
    are missing, so **no Gate 3 numbers have been seen**.
  - Files: runs/emref/eval/validation_001/perf.{json,md}. The user got an
    `info` email.
- **Pre-commitment** (PROGRESS.md, written before any Gate 3 data): the
  revision for validation 2/3 is PERFORMANCE AND MEMORY ONLY. No change to the
  energy function, EM protocol or step counts. Keep to it.
- **Revision: implemented, CPU-verified, committed (4e3bf5d5). Not yet run on
  a GPU.**
  - emref/gpu/zxcgr_torch.py: ZXCGR with its vectors on the GPU. selftest vs
    BatchZXCGR: dx 6e-12, ier/ncalls identical.
  - kernels_triton CDIE switch (cdie_shift in the fused kernel). batch_pot:
    Triton for both elec modes, and `build_pairs_compact` (int32 indices,
    per-chunk filtering). It is opt-in via `pot.compact_pairs`; flexref
    still uses its validated build_pairs.
  - protocol.em_stage: device ZXCGR plus per-stage stats in the log (evals,
    list builds, pairs, build/eval/zxcgr seconds). H3GPU_HOST_ZXCGR=1 gives
    the old path.
  - engine: batch size set from the atom count (budget 3e8 symmetric pairs at
    450/atom: 4.2k atoms -> 3x134, 6.4k atoms -> 4x100). Surface, REMARKs and
    PDB writing run in a spawn pool of ncores-1 CPU workers, overlapping the
    next batch's EM.
  - CPU tests all PASS (runs/emref/dev/t_em_device_cpu.log): compact lists ==
    old lists; Triton cdie == PyTorch; full EM energy_forces Triton ==
    PyTorch; device ZXCGR == host ZXCGR. Module smoke: pool and in-process
    PDBs identical except the DATE line.
- Expected speed: dev PeNi4 has 1.35M symmetric pairs per model. Try 6 of
  flexref measured ~13G pairs/s for this kernel, so the EM should take tens of
  seconds per pair. That is an estimate, not a measurement.

## EXACT NEXT ACTION (try 6/12), once STOP is gone
```
bin/submit_job.sh emref try gpu3090short --gpus 2 --cpus 16 --mem 64G -- \
  bash /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/emref/eval/scripts/em_dev_try.sh \
  "PeNi4_vs_ompC_ATCC_25922 LoGi1_vs_sltY_BAA_2469" 8
```
(Use ABSOLUTE script paths: jobs start in the repo root. Tries 1 and 4 were
wasted on path and cfg mistakes.)
em_dev_try.sh does the following:
1. Takes a src snapshot.
2. Runs t_em_device.py on the GPU: lists, Triton cdie, full energy
   Triton-vs-PyTorch, device-vs-host ZXCGR at 50 steps.
3. Runs the real module on both dev pairs, one per GPU, 400 models each.
   LoGi1/sltY at 6.4k atoms was the OOM case.
4. Runs per-pair collect_metrics perf.

Read in the output:
- the `[gpu] EMk:` stats lines
- `GPU terms` per batch, and the `finishing ... waited` line
- speedup = cpu_emref_s / gpu_seconds in each pair's perf.csv
- peak memory, which must be < 23,000 MiB

If speed is still short of 5x, the stats show where the time goes: list
builds (cut list_cut 10.5->9.5?), eval, zxcgr syncs, or the GPU terms / free
EM in _finish_batch. Each fix must be perf-only.

## Then validation 2/3
```
bin/submit_job.sh emref validation gpuA6000 --gpus 4 --cpus 32 --hours 3 -- \
  bash /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/emref/eval/scripts/em_validation.sh
```
em_validation.sh now passes ncores 8 per lane (H3GPU_NCORES). Validation 1
had only 8 CPUs shared by 4 lanes, which slowed setup. Afterwards:
1. `em_val_post.sh <valdir> 4`
2. evaluate.py perf + stats, which is the verdict
3. REPORT.md with a "For human review" section, updating
   runs/emref/eval/REVIEW_LIST.md with the new files: zxcgr_torch.py, the
   Triton CDIE branch, build_pairs_compact, finish_model
4. email, then `ledger.py finish emref`

## Ruled out / learned
- The emref util criterion passes even with host ZXCGR: the module-window
  util was 78.5%. Speed is the one failing Gate 2 criterion.
- CNS `minimize powell nstep=0` minimises to convergence. This is why the
  parity harness removes that line; see PROGRESS try 2.
- The 9_smoke_cpu_w* folders inside runs/emref/try_005_*/.../run/ are leftovers
  from my smoke test and are harmless.

## In-flight jobs
- None.
