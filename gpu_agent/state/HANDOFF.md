# Handoff

Written by session 6 (2026-12-15 20:02-). Stage: rigidbody VALIDATION 1/3 in
flight; stage0_baseline lanes still running.

## In-flight jobs
- rigidbody validation (THE run): Slurm 9978226 (gpuA6000, 6 h limit), started
  22:10:31 Dec 15, runs/rigidbody/validation_001_20261215-212912. One job, all
  16 held-out pairs in sequence (eval/scripts/rb_validation.sh 4096): per pair
  <val dir>/<pair>/run, haddock.out; slurm.out has "=== pair", "ok/FAILED pair"
  and "[rigidbody] took" lines. Expected end ~00:40 Dec 16. Check:
  `bin/wait_job.sh 9978226` (exit 3 = running). A duplicate (9978267,
  gpu3090, validation_002_*) started at the same moment and was cancelled
  unused; it counts, so rigidbody validations are 2/3 used. Never use
  validation_002 output.
- cpu_orig metrics for the 16 validation pairs: DONE, in
  <val dir>/metrics/rigidbody/<pair>/cpu_orig.csv (log <val dir>/
  metrics_cpu_orig.log). If the session died, re-run (it skips finished
  pairs): `PATH=$PWD/env/bin:$PATH ARMS=cpu_orig nice -n 19 bash
  runs/rigidbody/eval/scripts/rb_val_metrics.sh <abs val dir> 2`.
- stage0_baseline lanes on hpce705 (6 x 10 cores, 72 h limit, started
  2026-12-14 23:52): hpce705:2936431 2936490 2936557 2936620 2936700 2936768.
  At 21:00 Dec 15: all 16 emref_only arms done; flexref_end done for 5/16
  (RaCa2A19K_vs_sltY_ATCC, ApCe1, TeRu4_p83, RaCa2_vs_sltY_BAA, RaCa2_vs_sltY_
  ATCC); lanes 2/3/6 have 3 flexref_end runs each (~16 h each), so expect the
  last to finish ~04:00 Dec 17, inside the 72 h limit (23:52 Dec 17). Lane 4's
  LoGi1_m13_vs_sltY_BAA flexref_end is the long one. Check: `python3
  bin/ledger.py local-state hpce705:<pgid>` (exit 3 = running) and
  runs/stage0_baseline/baseline_00N_*/lane_status.tsv.

## Exact next actions
1. When 9978226 ends: read slurm.out (any FAILED pair?), record
   `ledger.py job-result`. Then gpu metrics on hpce705 (nice 19):
   `PATH=$PWD/env/bin:$PATH ARMS=gpu nice -n 19 bash runs/rigidbody/eval/
   scripts/rb_val_metrics.sh <abs val dir> 2` -> <val dir>/metrics/
   pairs_rigidbody.csv (needs all cpu_orig.csv first).
2. perf per pair: `env/bin/python analysis/collect_metrics.py perf --pair P
   --run-dir <val dir>/P/run --job-dir <val dir> --module rigidbody --out
   <val dir>/perf/P.csv`, concatenate (one header) -> perf.csv.
3. `analysis/evaluate.py perf --stage rigidbody --perf perf.csv --out
   runs/rigidbody/eval` and `evaluate.py stats --stage rigidbody --pairs
   <pairs csv> --out runs/rigidbody/eval`. Exit 2 = REVIEW (see brief).
4. Write runs/rigidbody/eval/REPORT.md (ending with "For human review"), commit,
   email (passed/failed), `ledger.py finish rigidbody passed|failed "..."`.
   Not yet emailed and must go in that mail: the toppar difference (below),
   the two CNS-behaviour findings of this session (capped force, ZXCGR
   threshold) and the RNG-stream difference.

## What this session found (details: PROGRESS.md, eval/scripts/cnscheck/README.md)
- Try 7 (fp64): fast (24x) and GPU-bound (util 96-100 %), but ensembles were
  shifted vs CPU (GPU minimised better than CNS). Cause 1: CNS gives
  INHIbit-capped pairs a force dE/dr2(capped r2) * 2 d although their energy is
  constant (measured on the CNS binary); my engine gave them zero force, so the
  rot180 clash poses escaped instead of failing the line search as in CNS.
  Cause 2: ZXCGR threshold is 3 * NMOL * tole^2 (NMOL = 2 molecules), not
  3 * ngroups (one-group rigmin phases had half CNS's threshold). Both fixed in
  kernels_triton.py, protocol_gpu.py, energy_ref.py, protocol_ref.py.
- Try 8: dev ensembles vs CPU all within noise (min KS p .11 PeNi4, .22
  LoGi1), 30x / 31x, util 98 / 100 %, peak 12-14 GiB.
- Earlier tries 4/5 (fp32) "agreed" only because fp32 noise broke line
  searches about as often as CNS's capped-force artefact does. fp64 is kept.

## Ruled out / notes
- Per-model agreement with CNS from the start is impossible: CNS consumes
  ~48,000 Lehmer draws inside `parameter nbonds` before separate.cns (count not
  constant, cause unknown), so initial poses differ (same distribution).
- dev/ diagnostics are gitignored; the ones that matter were copied to
  runs/rigidbody/eval/scripts/cnscheck/ (committed).
- My leftover background process `t_fullphases.py` (pid 3161154, nice 19, CPU
  diagnostic superseded by t_rb.py) could not be killed through the guard; it
  ends by itself.
- Toppar: this checkout's carbohydrate.param/.top differ from the 2026.5.0
  install; protein bond energy differs (458.807 vs 458.822 on PeNi4). Harmless
  for rigidbody scores; matters for flexref/emref parity (use the reference
  toppar or report it). Not yet emailed.
- Do not edit src/ while a job runs from it: jobs use a src snapshot.
