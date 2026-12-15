# Handoff

Written by session 3 (2026-12-15, ~11:20-12:00). Stage work: rigidbody (Gate 1
parity prep). No rigidbody try used (all work was interactive NumPy analysis,
not cluster jobs). stage0_baseline still running on hpce705.

## In-flight jobs
stage0_baseline lanes on hpce705 (6 x 10 cores, 72 h limit, started 2026-12-14
23:52): hpce705:2936431 2936490 2936557 2936620 2936700 2936768
Status at session 3 end: ALL RUNNING. The emref_only arms finished (rc=0 in
each runs/stage0_baseline/baseline_00N_*/lane_status.tsv); the flexref->end arms
(the long ones) are in progress. Nothing to collect yet. ETA ~Dec 16.
Check: `python3 bin/ledger.py local-state hpce705:<pgid>` (exit 3 = running)
and `cat runs/stage0_baseline/baseline_00N_*/lane_status.tsv`.
When all arms show rc=0: collect metrics (collect_metrics.py models/pairs/final)
for flexref, emref, integration with arms cpu_orig + cpu_reseed, commit under
runs/stage0_baseline/eval/, then email step-5 noise table (SD(reseed-orig),
1.5xSD margins, NOISE_ALARM exceedances, deterministic metrics, platform check).

## What session 3 did
1. Reviewed + committed session 2's uncommitted rigidbody code (commit 66056141):
   - energy_ref.py grad funcs + inhibit_r2: energy terms STILL match the CNS
     probe exactly (ran probe/cmp_energy.py: vdw 4dp, elec r=1.0 to ~5e-6, air
     ~3dp over 20 dev models). The +grad additions did not disturb parity.
   - nonbonded_grad/air_grad gradients match central finite differences
     (vdw ~7e-7, elec/air ~5e-10); ZXCGR (zxcgr_ref.py) converges on a quadratic
     (14 calls) and Rosenbrock (76 calls -> (1,1)). Self-consistent; test at
     runs/rigidbody/dev/gradcheck.py (gitignored, persists on disk).
   - protocol_ref.py: NOT yet CNS-parity-checked pose-by-pose (see below).
   NOTE: that commit also carried the user's pre-session, re-approved driver
   changes (run_agent.sh usage-limit handling + README) which rode along via
   commit.sh's `git add -A`. I did not author them; left exactly as found.

2. Clarified the gate structure (big de-risking):
   Gate 1 = energy parity "for the SAME input coordinates" (energy function, NOT
   the minimiser trajectory). Rigidbody terms: vdw, elec, air, desolv, bsa,
   score. Gate 3 = DISTRIBUTIONAL TOST (margin 1.5xSD seed noise) over seed set
   5001-10000, not per-model matching. => The ZXCGR minimiser does NOT need to
   reproduce CNS poses atom-for-atom; it needs the same algorithm giving a
   statistically equivalent ensemble. Initial placement already matches CNS to
   5.6e-4 A (probe/dbg1.py: System.initial(918) vs CNS init_918.pdb).

3. vdw/elec/air parity: DONE (exact). desolv/bsa/score: NOT in cnsio/energy_ref
   yet. Worked the SASA blocker session 2 was stuck on (its fudge factors):
   - CNS: `surface mode=access accu=0.075 rh2o=1.4` (see cns/bsa.cns). Per-atom
     SASA weighted by ASP (store1) from cns/def_solv_param.cns.
     bsa = SASA(freeA)+SASA(freeB)-SASA(complex); CNS ref 601.188 for
     rigidbody_1.pdb. desolv = Sum(SASA_cplx*ASP)-Sum(SASA_free*ASP); ref -2.534.
   - FOUND: surface radius R_atom = sigma/2 (sigma=(A_ii/B_ii)^(1/6)), probe 1.4.
     No fudge. Per-atom RMS vs CNS 0.76 A^2 (sigma/2 beats rmin/2 at 3.95 and
     sigma at 19.5). Scripts: probe/sasa_radtest.py, sasa_bsa.py, sasa_conv.py.
   - RADIUS CONFIRMED sigma/2: element-based sets (Bondi, Chothia, Richards,
     CNS-DNA/2) all give per-atom RMS 4-11 A^2, far worse than sigma/2's 0.75
     (probe/sasa_bondi.py). CNS uses per-type radii = sigma/2, not an element
     table. So the radius is NOT the problem.
   - OPEN PROBLEM is a METHOD/DISCRETISATION difference, not radii: my Fibonacci
     dot-SASA CONVERGES (npts 2k->60k) to +1.61% above CNS absolute SASA. My
     converged value = the true analytic SASA for radius sigma/2+1.4; CNS's
     `surface accu=0.075` is ~1.6% lower, i.e. CNS's dot scheme is coarse and
     underestimates. BSA came out 617.18 vs CNS 601.188 = +16 A^2, OUTSIDE the
     5 A^2 Gate-1 tol. To match the Gate-1 REFERENCE (CNS) I must reproduce CNS's
     surface discretisation, NOT the converged value and NOT a scale fudge
     (session 2's fudge was papering over exactly this).

## Exact next action (rigidbody)
Match CNS's surface DISCRETISATION so BSA lands within 5 A^2 WITHOUT a fudge
(radius sigma/2 is settled; this is a desolvation/surface term, AI-POLICY
requires care, do not hack it with a scale factor):
  a) Understand CNS `surface mode=access accu=0.075`: what dot scheme / how many
     dots per atom does accu=0.075 produce? CNS underestimates the true area by
     ~1.6% with this setting. Options: (i) replicate CNS's exact dot set so my
     estimate carries the same -1.6% discretisation and agrees; (ii) find CNS
     surface docs/source for the dot-generation (icosahedral subdivision?) and
     the accu->ndots mapping. A principled match, not a tuned multiplier.
     Lead: dna param has explicit $vdw_radius_* (C 3.7 etc.) and the protein
     param comments "sigma = vdw radius / 2^(1/6)" at line ~1626 -- context, but
     element radii already ruled out for the PROTEIN surface.
  b) Once SASA matches (BSA within 5 A^2 on rigidbody_1.pdb, ideally <2), add
     per-atom ASP by reproducing cns/def_solv_param.cns selection logic
     (name/resn patterns, factors arofac 6.26 alifac 1.27 polfac 2.30), then
     compute desolv and check vs -2.534 (tol max(0.5,1%)).
  c) Wire sasa/bsa/desolv + the rigidbody HADDOCK score (weights from the module
     defaults.yaml / bestener.cns: it0 uses ~0.01*vdw + 1.0*elec + 1.0*desolv;
     confirm exact weights) into cnsio.py/energy_ref.py as reviewed functions,
     each with the AI-written-unreviewed header.
  d) THEN build parity.csv (pair,model,term,cns,gpu) on the 2 DEV pairs only
     (never validation) and run analysis/evaluate.py parity. Only after Gate 1
     passes: write the GPU kernel (Gate 2 perf) and validate (Gate 3).

## Ruled out / notes
- Minimiser pose-by-pose CNS parity: NOT required (Gate 1 is same-coords energy;
  Gate 3 is distributional). Don't chase it.
- SASA undersampling as the +1.6% cause: ruled out (converges at +1.6%).
- Element-based surface radii (Bondi/Chothia/Richards/CNS-DNA): ruled out, per-
  atom RMS 4-11 vs sigma/2's 0.75 (probe/sasa_bondi.py). Radius = sigma/2.
- probe/*.py and runs/rigidbody/dev/*.py are gitignored but persist on disk.
  rigid_ref.py (probe-local) wires cnsio+energy_ref+zxcgr for the probe dir.
- CNS reference data in probe/: rigidbody_1..20.pdb (models), probe_energy.out
  (PROBE vdw/elec/air lines), init_918/919/5918.pdb (CNS initial poses),
  sasa_cplx_1.pdb / sasa_free_1.pdb (per-atom SASA in cols 60-66; the "free"
  file holds the peptide only).
