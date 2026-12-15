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
   - SOLVED what the gap IS (via CNS probes, accu_probe.inp/out): CNS segid-B
     SASA vs accu = 0.075->1783.55, 0.02->1806.71, 0.005->1811.1, 0.001->1812.11.
     My Fibonacci-converged value is 1812.29. So CNS CONVERGES TO MY VALUE as
     accu->0 (diff 0.2 A^2 = 0.01%). => radius sigma/2 is EXACTLY right, and the
     +1.6% at accu=0.075 is PURELY CNS's coarse dot discretisation. The Gate-1
     REFERENCE is CNS@0.075 (=1783.55 for segid B; BSA remark 601.188), so the
     GPU SASA must REPRODUCE CNS's coarse accu=0.075 dot scheme, NOT the
     continuum (that was +16 on BSA, fails) and NOT a scale fudge.
   - CNS surface source is NOT in the repo: varia/cns1.3/source/cns.f only has
     `CALL SURFAC` (a stub). So the accu->dot-scheme must be reverse-engineered
     from CNS runs (I can run CNS at any accu; per-atom CNS SASA is in
     sasa_free_1.pdb cols 60-66 for fitting).

   HOW TO RUN CNS (confirmed working this session):
     cd runs/rigidbody/dev/probe
     TOPPAR=/projects/btl_scratch/bucar/haddock3_gpu/src/haddock/cns/toppar \
       nice -n 15 /projects/btl_scratch/bucar/haddock3_gpu/src/haddock/cns/bin/x86_64-linux.bin \
       < accu_probe.inp > accu_probe.out 2>&1
     (`display ...` lines print to the .out; `@@TOPPAR:` resolves via the env
     var. Sub-second for surface probes; light, run interactively like session 2.)

## Exact next action (rigidbody)
Match CNS's surface DISCRETISATION so BSA lands within 5 A^2 WITHOUT a fudge
(radius sigma/2 is settled; this is a desolvation/surface term, AI-POLICY
requires care, do not hack it with a scale factor):
  a) Reverse-engineer CNS's accu=0.075 dot scheme so GPU SASA reproduces
     CNS@0.075 per-atom (target: sasa_free_1.pdb cols 60-66, and BSA 601.188).
     This is the whole remaining blocker; radius is settled (sigma/2). Approach:
     CNS `surface` is X-PLOR's accessible-surface dot method; accu controls dot
     density. Likely an icosahedral/geodesic point set with N(accu) points.
     Probe CNS at many accu to map accu->effective-ndots (area deficit vs the
     continuum scales ~accu^1.1-1.2 in the data above). Then generate the SAME
     dots in the GPU kernel. Check literature for the X-PLOR/CNS surface dot
     generation (Lee-Richards 1971 numerical; the stored X-PLOR point table).
     Do NOT use a tuned scale factor -- match the scheme (AI-POLICY: desolv).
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
