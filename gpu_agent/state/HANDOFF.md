# Handoff

Written 2026-12-16 ~22:45 (session 11). Stage: flexref (active; tries 10/12
used; validations 1/3 — validation_001 submitted, PENDING). stage0_baseline
PASSED. rigidbody FAILED (closed; reopen only if the user writes DECISIONS.md
— still empty). PROGRESS.md "## flexref try 8..10" entries are the record.

## Where things stand
- Gate 1 PASS (eval/parity.{json,md}, 4b0e097b; scoring path unchanged since).
- Try 10 (job 9980586) = the code being validated (commit after 40e29933,
  see git log "CNS-identical loop/proline trees, pad-lane fix, tree TAD on"):
  all GPU equality tests pass; module 200 dev PeNi4 models in 10.9 min (~18x
  vs CNS), peak 13.3 GB, util ~100 % in the module window; LoGi1 (sltY)
  projected ~23x, disulfide held (SG-SG 2.02 A).
- validation_001: Slurm **9980650**, gpu3090, 3 GPUs, 12 cpus, 96G, 6 h,
  runs/flexref/validation_001_20261216-222622, script
  runs/flexref/eval/scripts/fr_validation.sh (3 lanes, LPT by CNS time; max
  lane 71 h CNS -> ~4.1 h at 17.6x). PENDING (Priority): my priority 2,
  fairshare 0; another user streams short 1-GPU jobs at priority 10-13, so
  the start may take hours. gpuA6000 is worse (multi-day 4-GPU jobs at
  priority 2001). Do NOT submit a second copy elsewhere (rigidbody lost a
  validation that way). If it has not started and you must change it, cancel
  with bin/cancel_job.sh (never-started jobs are refunded by
  `ledger.py reconcile`).

## Exact next action
1. `bin/wait_job.sh 9980650` until it ends (or check squeue). The src
   snapshot is taken when the job STARTS: do not edit src/ while it is pending.
2. When done: `runs/flexref/eval/scripts/fr_val_post.sh <VALDIR> 8` (perf per
   pair with that pair's GPU, metrics gpu arm vs original 03_flexref, copies
   stage0 cpu_orig/cpu_reseed, pairs). Check every pair has rc 0 and 400
   models (lane_*.log, <pair>/times.txt).
3. `env/bin/python analysis/evaluate.py perf --stage flexref --perf <VALDIR>/perf_input.csv --out runs/flexref/eval`
   and `... stats --stage flexref --pairs <VALDIR>/metrics/pairs_flexref.csv --out runs/flexref/eval`.
   Exit 0 PASS / 1 FAIL / 2 REVIEW (then action-needed mail, ledger blocked).
4. Write runs/flexref/eval/REPORT.md (format of runs/rigidbody/eval/REPORT.md)
   with "For human review" (list below), commit eval/*.{json,md}, email
   (bin/notify.sh), `ledger.py finish flexref passed|failed "<line>"`.

## For human review (collect into the report)
- tad_topology.build_tree: loop cut (SG-SG offered last; matched CNS on the
  receptor disulfide and a backbone loop), terminal merge with cut bonds
  absent, Pro ring + Pro CA-C rigid (empirical, from CNS probes with modified
  torsiontop.cns; mechanism in CNS unknown). Trees identical to CNS on 9 dev
  models (t_tree_pair.py). UNVERIFIED: loops entirely inside the flexible
  peptide (6 validation peptides are cyclic, SG-SG cut assumed).
- batch_pot.set_tad_subset: TAD forces include bond/angle terms spanning groups
  (cut bonds hold loops closed).
- batch_tad.TADBatchTree: prefix-sum tree sums (== dense to round-off).
- kernels_triton._pair_nb_kernel: padding lanes masked from atomics.
- everything listed in earlier sessions (schedule.py, em.py, energy terms,
  REMARK writer, Maxwell/thermostat, TAD masses) — see PROGRESS.

## Learned / ruled out
- The "30x faster" symmetric pair kernel (try 6) was never fast in production:
  padding lanes of the static buffers all added to F[0]. Benchmarks must use
  the production (padded) buffers.
- fp32 Cholesky + refinement is not safe for back trees (cond 1e7 after
  scaling).
- Interface (store5) differences between CNS and GPU trees seen with MD-run
  dumps vanish with no-MD dumps; compare trees with mk_topo_run.py ... nomd.
- Always run `_read_defaults('flexref')` + a CPU module smoke before a try
  that touches defaults.yaml (try 9 lane A lost to a missing `precision`).

## In-flight jobs
- 9980650 (flexref validation_001, gpu3090, PENDING at 22:30).
