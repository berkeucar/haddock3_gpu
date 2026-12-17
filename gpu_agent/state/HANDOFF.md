# Handoff

Written 2026-12-17 ~03:35 (session 11). stage0_baseline PASSED. rigidbody
FAILED. flexref **BLOCKED — awaiting user review** (tries 10/12, validations
1/3; 2 tries + 2 validations left). emref/integration pending.
PROGRESS.md "## flexref ... VERDICT: FAIL" is the detailed record.

## THE OPEN DECISION (do this first)
flexref validation 1/3 (job 9980650, runs/flexref/validation_001_20261216-222622)
finished clean: **Gate 1 PASS, Gate 2 PASS (16.1x, util 100%, 21.3 GiB), Gate 3
FAIL.** The GPU scores ~10 kcal/mol BETTER than CNS (fr_score_median -10.1,
fr_paired_dscore_median -10.7; both ~2.2sigma beyond margin; p_bias 1.8e-4).
L-RMSD metrics pass. The GPU packs the peptide tighter into the interface
(+78 A^2 BSA, better vdw/elec/desolv/air; higher bonded strain). Full analysis:
runs/flexref/eval/REPORT.md.

I emailed the user **action-needed** and marked the stage **blocked**. They
answer in `state/DECISIONS.md` (currently empty). Two options I gave them:
 (a) ACCEPT better-scoring behaviour -> `ledger.py finish flexref passed
     "accepted by user <date>"`, then do emref.
 (b) FIX: implement CNS-style high-T velocity reassignment at stage starts and
     re-validate (2 tries + 2 vals left).

**At the start of the next session: read DECISIONS.md and act on their answer.**
If still empty, do NOT guess and do NOT start emref (it reuses this kernel and
inherits the same velocity-init question). Wait / work only on things their
answer cannot invalidate.

## If the user chose (b) FIX — the candidate and how to test it
Hypothesis for the +10 kcal: the GPU draws Maxwell velocities at the stage BATH
temperature (`batch_tad.maxwell_u_batch`, called in `batch_md.stage`), while CNS
`reassign true` injects Cartesian Maxwell at a very high effective T (hot 5e5 K,
cool1 5.7e5 K, cool2 1.9e5 K, cool3 0.8 K — measured from CNS logs), erased by
tcoupling in ~5-10 steps. A calmer start -> tighter settle. The fix = reproduce
CNS's reassignment:
- `tad.cns_reassign` + `reassign_plan` exist (reconstructed by probing the CNS
  binary; TAD_NOTES.md item 3) but are **UNVERIFIED on the full system** (base-
  group rule for small trees unpinned). Verify them first against CNS on a dev
  model (a deterministic known-velocity probe) before trusting them.
- The dev-pair bias is only -4.3 (within margin), so you CANNOT confirm a fix
  on dev pairs by the gate; you can only check (i) cns_reassign reproduces CNS's
  velocity map, and (ii) the dev-pair paired dscore moves toward 0. Confirming
  on the held-out panel is a validation submission (2 left) and must not be
  iterated (p-hacking; STATS_PLAN §7.2) — one principled change, one validation.
- Simpler alternative worth weighing: CNS's high-T kick is erased in ~10 steps;
  maybe the bias is from the ABSENCE of that transient disruption. A cheaper
  test: draw Maxwell at a high T (e.g. match CNS's per-stage reassign T) WITHOUT
  the full Cartesian-reassign machinery, and see if the dev-pair score shifts.

## State of the code (all committed on gpu-dev, pushed)
- flexref GPU path validated at commit af718df; HEAD is 83218a2 (= af718df +
  the eval report/review-list/email, no src change). The validated code:
  TADBatchTree (prefix-sum tree sums, default), CNS-identical torsion trees for
  disulfide loops + prolines, pair kernel padding-lane fix, gpu_batch=200 +
  gpu_mem_gib=20.5 allocator cap. All GPU equality tests pass (try 10).
- runs/flexref/eval/: parity, perf, stats (.json/.md), REPORT.md, REVIEW_LIST.md,
  email_flexref.txt — all committed.

## Ruled out / learned
- The +10 kcal is NOT a scoring bug: Gate 1 parity passes on given coordinates.
  It is a trajectory/sampling difference.
- It is NOT a few outliers: 15/16 pairs, per-model paired median -10.3 (n=6392).
- It is NOT the peptide drifting off: L-RMSD metrics pass (gpu as near-native as
  a CPU reseed).
- Dev pairs underestimate it (-4.3 vs -10.7): small/rigid peptide. Any future
  dev-only check will look better than validation.

## In-flight jobs
- None. Validation 1/3 (9980650) COMPLETED and recorded.
