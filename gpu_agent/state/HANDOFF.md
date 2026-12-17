# Handoff

Written 2026-12-16 ~17:55 (session 10). Stage: flexref (active; tries 8/12 used
incl. try 8 in flight; validations 0/3). stage0_baseline PASSED. rigidbody FAILED
(closed; reopen only if the user writes DECISIONS.md — empty so far).
PROGRESS.md "## flexref" entries from session 9 on are the detailed record.

## Status of the gates
- **Gate 1 PASS** (eval/parity.{json,md}, committed 4b0e097b): 240 CNS-rescored
  models on the 2 dev pairs (PeNi4 120 + LoGi1 120), every term 240/240 within
  tolerance, r = 1.000. CNS refs: runs/flexref/dev/parity_{PeNi4,LoGi1};
  GPU CSVs from tries 4 and 5; concatenated runs/flexref/eval/parity.csv.
- Gate 2/3: not run yet (validation 0/3). Infrastructure READY:
  runs/flexref/eval/scripts/fr_validation.sh (one lane per GPU of the job,
  LPT assignment by CNS time, real module via haddock3 --extend-run from the
  original 02_seletop, ORIGINAL seeds (STATS_PLAN §3), src snapshot +
  H3GPU_GA) and fr_val_post.sh VALIDATION_DIR (frozen collect_metrics perf
  per pair with a per-pair job dir whose `devices` names that pair's GPU;
  models for the gpu arm; copies stage0 cpu_orig/cpu_reseed; pairs). Then
  `evaluate.py perf --stage flexref --perf <V>/perf_input.csv --out runs/flexref/eval`
  and `evaluate.py stats --stage flexref --pairs <V>/metrics/pairs_flexref.csv --out runs/flexref/eval`.
- Budget for validation: 6 h per job. Sum of CNS flexref time over the 16
  validation pairs = 200 h. Need (speedup x GPUs) >= ~36. Submit with e.g.
  `bin/submit_job.sh flexref validation gpu3090 --gpus 4 --cpus 16 --mem 128G --hours 6 -- <abs path>/fr_validation.sh`
  (dlhost10 had 8 idle 3090s at 17:30). Decide the GPU count from try 8.

## Module path (built + verified this session)
- flexref `gpu` parameter (default false) + gpu_batch/gpu_pair_precision/
  gpu_device (defaults.yaml); flexref/__init__.py branches to
  gpu/engine.run_flexref_gpu, then the shared _score_and_export.
- engine.py: CNS-format REMARKs per model. t_remarks.py vs CNS's own REMARKs
  (same coordinates): rms-devs <= 3e-6 rel, AIR/CV violations exact,
  internal energies within 0.005 kcal, orientation 2e-4 A. total =
  vdw+elec+air+cdih (as the real CNS outputs). Exact surface shortcut
  (surface.py, t_surface.py |d| <= 3e-12, 18x faster).
- Try 5 ran the real module on 100 dev models on GPU: OK (898 s protocol).
  vs CNS same starts (dev, not a gate): score -87.1 vs -82.9, paired -4.8
  (CPU reseed-vs-orig over validation pairs: paired -3.9, margin 6.0).

## Speed work (the open problem)
- Try 6: pair-kernel cost was the SCATTERED j-side atomics. Symmetric pair
  lists (each pair as (i,j) and (j,i), sorted by i, in-block segmented sums,
  no j-side atomics) are ~30x faster (cool3 137 -> 4.4 ms/call). Now in
  production (batch_pot.build_pairs, sym_lists=True with Triton).
- Tiled AIR kernel in production (was 3.5 ms/call with scattered atomics).
- Next bottleneck: TAD algebra (fp64; frames, inertias, mass matrix
  einsum, batched Cholesky) ~120 ms/step in cool3 at B=400 before these
  fixes. Small bmm already replaced by elementwise mm/mv; k3 reuses k2's
  positions-only quantities (M, Cholesky).
- Tries run from a src snapshot (export PYTHONPATH + H3GPU_GA!).

## Exact next action
1. Try 8 (job 9980258, runs/flexref/try_008_*): step 1 = t_batch_pot.py on
   GPU fp64 (production path: Triton + symmetric lists + tiled AIR vs the
   independent MDPotential) -> must print BATCH POT PASS; step 2 = real module
   on all 400 dev PeNi4 models -> per-pair GPU time (CNS: 383 min). Record
   ledger job-result, PROGRESS entry.
2. If PASS and the time allows a 16-pair validation in 6 h on <= 4-8 GPUs:
   run the dev-pair sanity metrics (collect_metrics gpu vs cpu_orig on the 400
   models, as in PROGRESS try 5), then submit validation 1/3.
3. Otherwise: speed up the TAD algebra (profile first), 3 tries left.

## In-flight jobs
- 9980258 (flexref try 8, gpu3090short).
- local: a CPU interpret-mode t_batch_pot.py (Triton symmetric path, started
  17:38 by this session, log runs/flexref/dev/scratch/t_batch_pot_sym.log);
  harmless, let it finish (`pgrep -f t_batch_pot.py`).
