# Handoff

Written by session 6 (2026-12-15 20:02 – 2026-12-16 00:40). Stage: rigidbody
CLOSED (FAILED, reported); flexref STARTED (ledger), survey + design written,
no code yet. stage0_baseline lanes still running.

## Ledger state
- stage0_baseline: active. emref cpu_orig/cpu_reseed metrics for all 16 pairs
  DONE (runs/stage0_baseline/eval/metrics/emref, pairs_emref.csv). flexref +
  integration arms NOT yet collected (baseline flexref_end runs not all done).
- rigidbody: FAILED. tries 8/12, validations 2/3. Gate 1 + Gate 2 pass; Gate 3
  fails on rb_top4pct_lrmsd_median dispersion (1.46x, Holm p .032). Full
  verdict runs/rigidbody/eval/{REPORT.md,stats.md,perf.md,REVIEW_LIST.md},
  emailed (failure). Do NOT reopen unless the user writes state/DECISIONS.md:
  if they accept it (score metrics pass; dispersion is a plausible n=16
  artifact of the uninformative L-RMSD metric), `ledger.py finish rigidbody
  passed "accepted by user <date>"`. 1 validation remains for it if they want a
  code change tried — but the only lever is reproducing CNS's RNG stream
  (likely infeasible; see REPORT).
- flexref: active (just started). tries 0/12, validations 0/3.

## In-flight jobs
- stage0_baseline lanes on hpce705 (6 x 10 cores, 72 h, started 2026-12-14
  23:52): hpce705:2936431 2936490 2936557 2936620 2936700 2936768. At 00:40
  Dec 16: all 16 emref_only done; 9/16 flexref_end done (RaCa2A19K, ApCe1,
  PeNi2, TeRu4_p83, TeRu4_p59, LoGi1_m13_vs_sltY, RaCa2_vs_sltY_BAA,
  RaCa2_vs_sltY_ATCC, RaCa15). 7 flexref_end left; expect finish ~Dec 16-17,
  inside the 72 h limit (23:52 Dec 17). Check: `python3 bin/ledger.py
  local-state hpce705:<pgid>` (exit 3 = running), baseline_00N_*/lane_status.tsv.
- No GPU jobs running. No leftover agent processes except a long-finished
  diagnostic.

## Exact next actions
1. **Start flexref GPU work.** Read runs/flexref/eval/DESIGN.md first — it has
   the full protocol, the strategy, and the gotchas. Summary: 400 torsion-angle
   MD trajectories (EM + hot + 3 cooling TAD stages + EM); reuse the rigidbody
   energy kernels/parity harness (that was the point of doing rigidbody first);
   the hard new piece is torsion-angle dynamics matching CNS. Begin with Gate 1
   scope: GPU energies (now incl. bonded + dihedral-restraint terms) = CNS for
   the same flexref coordinates on the 2 dev pairs, using the REFERENCE toppar
   (bonded terms differ with this checkout's toppar — DESIGN.md).
2. When all 16 baseline flexref_end finish: collect the flexref noise arm,
   `PATH=$PWD/env/bin:$PATH nice -n 19 bash runs/stage0_baseline/eval/scripts/
   collect_arms.sh flexref 2` (needs all 16; skips none-ready). Then the
   stage0 step-5 noise email is still owed to the user (emref table is in
   PROGRESS 22:15; add flexref + the platform-check result + the emref
   non-determinism note), and the integration arm.
3. stage0 platform check (try_001) already PASSED: emref re-run with original
   seeds = original bit-for-bit on hpce705 (eval/platform_check.md). So
   cpu_reseed-cpu_orig has NO machine component. Include in the step-5 email.

## What rigidbody taught that flexref inherits
- INHIbit-capped nonbonded pairs carry a force dE/dr2(capped)x2d though their
  energy is constant (CNS behaviour, measured). In energy_ref/kernels.
- ZXCGR (and any CG/EM) convergence: 3*NMOL*tole^2, NMOL=2 molecules. (Powell
  EM in flexref uses `minimize powell`, different routine — check its criterion
  separately.)
- GPU does NOT reproduce CNS's RNG stream position (~48k nbonds draws in
  rigidbody). flexref has separate/randrot OFF, so the exposure is smaller
  (only restraint removal + MD velocities), and flexref's gating uses PAIRED
  metrics from the same rigidbody start, which should be far more robust than
  rigidbody's unmatched L-RMSD that failed. Still, match seeds where possible.
- Toppar difference (carbohydrate.param/.top) changes bonded energies; use
  parity.TOPPAR for flexref parity.
- Diagnostics that probe the CNS binary live in runs/rigidbody/eval/scripts/
  cnscheck/ (committed); the dev/ scratch is gitignored.

## Conventions confirmed this session
- Jobs run from a src snapshot; safe to edit src/ while a job runs.
- Validation of a 16-pair stage: ONE job, all pairs sequentially, on a non-short
  partition (gpuA6000/gpu3090; the 1-h short partitions can't hold it). Queues
  are deep (waited ~45 min). Do NOT submit two copies to race partitions — the
  scheduler may start both (it did; cost a validation). Submit one, wait.
- rb_val_metrics.sh regenerates gpu.csv every run (no skip guard) and takes
  >20 min for 16 pairs x 10,000 models — runs past the 10-min background limit;
  run per-pair or accept the restarts. cpu_orig has a skip guard.
