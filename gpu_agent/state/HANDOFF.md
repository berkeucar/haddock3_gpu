# Handoff

Written 2026-12-16 ~06:40. Stage: flexref (active, tries 0/12, validations 0/3).
stage0_baseline CPU lanes still running on hpce705. rigidbody FAILED (closed;
reopen only if user writes DECISIONS.md — none yet).

## stage0_baseline — baseline lanes (check every session)
6 lanes on hpce705, nice, started 2026-12-14 23:52, 72 h limit ⇒ deadline
2026-12-17 23:52. ids: hpce705:2936431 2936490 2936557 2936620 2936700(DONE)
2936768. At 06:00 Dec 16: all 16 emref_only done; 11/16 flexref_end done; the
last 5 (OdMa2_vs_ompC_BAA, PeNi4_m41_vs_lamB, RaCa2_vs_ompC_ATCC,
TeBi1_m2_vs_ompC_ATCC, WiCa1_vs_malE_ATCC) were ~57% through their 03_flexref
at 06:00 — expect finish within the window. Check:
`python3 bin/ledger.py local-state hpce705:<pgid>` (exit 3=running), and
grep flexref_end rc=0 in baseline_00*/lane_status.tsv (want 16).
WHEN ALL 16 flexref_end DONE: collect the flexref noise arm, then the
integration arm, then send the owed stage0 step-5 noise email (emref table is
in PROGRESS 2026-12-15 22:15; add flexref + the platform-check PASS from
try_001 + the emref-nondeterminism note). The 60 cores are fully used by these
lanes, so DO NOT run CNS parity/probe jobs on hpce705 until they finish.

## flexref — what is DONE and VERIFIED
- Energy/force parity (Gate 1 scope): forcefield.py + energy.py match CNS to
  print precision on ALL 10 terms, dev pair PeNi4 models 1 & 4
  (runs/flexref/dev/parity_PeNi4/p.csv). Gate 1 needs ≥200 models/≥2 pairs to be
  FORMAL — a mechanical scale-up of parity.py (`ref` runs CNS on hpce705, so
  wait for the baseline to free the cores), not a code problem.
- Torsion trees IDENTICAL to CNS (fle/side/back) — t_tree.py. Needed the group-
  numbering fix (committed, f1325333).
- TAD integrator MECHANICS validated by energy conservation (t_integ.py, commit
  75cdff03): free motion KE conserved to 1e-12; full force field Etot conserved
  rel 3e-12, drift ~h^4, stable at the real dt 0.016 ps. The multibody dynamics
  core (mass matrix, Coriolis, RKN4, force projection) is sound.

## flexref — what is NOT verified / NOT built (the open work)
- cns_reassign (tad.py) claimed 64/64 on a peptide but NOT re-verified on the
  full system; base-group rule for small trees unpinned (t_base.py). Only needed
  for a deterministic CNS-vs-GPU trajectory check, NOT for production (draw GPU
  velocities from Maxwell directly).
- NO protocol driver yet: powell EM, the 4-stage cycle stepper (temp/restraint/
  kinter ramps, per-stage trees, `topo reset`), tcoupling thermostat check, and
  CNS-format model output. FULL turnkey spec with exact parameters is in
  runs/flexref/eval/TAD_NOTES.md ("Protocol driver spec"). Build each piece and
  validate it against CNS/physics — do NOT build the whole thing blind.

## Key reframing (confirmed from STATS_PLAN §5/§6 this session)
Gate 1 = ENERGY parity only (done). Gate 3 = PAIRED statistics (fr_paired_
dscore/lrmsd, same rigidbody start) within stage0 noise = ensemble equivalence,
NOT bit-matching. The velocity-RNG mismatch (GPU can't reproduce CNS's stream,
the rigidbody failure mode) is tolerated BY DESIGN via the paired metrics. So
the integrator needs correct PHYSICS (right force field, schedule, thermostat,
restraint ramps), not step-by-step CNS reproduction. Don't sink tries into
trajectory bit-matching.

## Exact next action
1. Start of session: baseline check (above). If all 16 flexref_end done, do the
   stage0 collection + step-5 email first (it is owed).
2. flexref: begin the protocol driver per TAD_NOTES "Protocol driver spec",
   in build order: (a) powell EM on GPU + a physics check (energy decreases,
   gradient→0) and, once cores free, a CNS `minimize powell` parity on a dev
   model; (b) the cycle stepper + tcoupling, checking T tracks the bath on a
   short probe; (c) wire the full protocol and run ONE dev model end-to-end,
   compare its final energies/structure distribution against the CPU reseed.
   Only after a dev model runs clean: formal Gate-1 parity scale-up, then a
   validation submission. No GPU `try` is needed for any of the local physics
   checks — save the 12 tries for real GPU runs.

## In-flight jobs
- hpce705 baseline lanes (above). No GPU jobs. No stray processes.
- All work committed and pushed through 75cdff03.
