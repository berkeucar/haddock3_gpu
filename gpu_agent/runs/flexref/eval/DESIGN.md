# flexref GPU port — design notes (session 6 survey)

Written by an AI agent; not yet reviewed. No code yet. This records the
protocol so the next session starts with a plan, not a blank page. Reference:
`src/haddock/modules/refinement/flexref/{__init__.py,cns/flexref.cns}` at
3105ef38. Config (STATS_PLAN §2): `sampling_factor=1`, `ssdihed=alphabeta`,
`npart=2`, so **400 input seletop models → 400 trajectories**, one CNS job
each.

## What flexref does per model (cns/flexref.cns)
1. read topology/params; `separate=False`, `randrot=False` (defaults) → the
   molecules are NOT re-placed; flexref starts from the rigidbody pose. The
   only seed-driven randomness is: random restraint removal (`noe cv $npart`,
   npart 2) and the **MD initial velocities** (`set seed $seed`; seed =
   the input model's own seed, inherited: `seed=model.seed`).
2. `flex_segment_back.cns` defines the flexible segments (peptide B fully
   flexible: fle_sta/end/seg; ssdihed=alphabeta adds backbone dihedral
   restraints on SS elements).
3. EM: `minimize powell nstep=200 drop=10`.
4. **Torsion-angle dynamics (TAD)**, the hot loop and the hard part:
   - `torsiontop.cns` builds the torsion-angle topology tree.
   - `sa_ltad_hightemp.cns`: 500 steps at 2000 K, timestep 0.002×tadfactor(8).
   - `sa_ltad_cool1.cns`: 500 steps, 2000→... K (restraint scales ramp).
   - `sa_ltad_cool2.cns`: 1000 steps (side chains flexible).
   - `sa_ltad_cool3.cns`: 1000 steps (backbone flexible).
   Each cooling stage re-runs flex_segment + torsiontop, ramps NOE scales
   (unambig/ambig/hbond) and dihedral scales, and couples to a heat bath.
5. final EM: `minimize powell nstep=200 drop=10`.
6. `calc_free-ene.cns`, scaling, print REMARKs (same header machinery as
   rigidbody's print_coorheader.cns), write PDB.

## Why this is much harder than rigidbody
- rigidbody was a 6-DOF-per-group conjugate-gradient minimiser on rigid bodies;
  flexref is full **MD in torsion-angle space** (TAD): internal-coordinate
  Lagrangian, a tree of torsions, per-step force→torsion-acceleration solve.
  The integrator, not just the energy, has to match CNS.
- ~4,500 atoms, ~3,000 TAD steps per model, 400 models. Deep and sequential
  per trajectory (unlike rigidbody's 10,000 shallow independent ones).
- Energy terms are the SAME family as rigidbody (vdw/elec/AIR + now bonded,
  dihedral restraints), so the **energy/force kernels and the parity harness
  from rigidbody are reusable** (that was the stated reason to do rigidbody
  first). The INHIbit capped-force rule and toppar caveat carry over.

## GPU strategy (PRIORITY §1)
Batch the nonbonded + AIR (+ bonded) force evaluation across the 400
trajectories on one GPU; all 400 share one receptor topology and one restraint
table. Options, least-to-most ambitious:
1. **Offload only the force evaluation**, keep CNS's TAD integrator — smallest,
   safest, but needs CNS↔GPU per step (likely too much traffic; CNS can't call
   out per step without surgery). Probably not viable without CNS source.
2. **Reimplement TAD on GPU**, batched over 400 models, verified against CNS
   per step on dev pairs (as rigidbody's protocol_ref was). Large, the real
   work. Reuse rigidbody's energy_ref/energy_gpu/kernels and parity harness.
3. Hybrid: Cartesian-space MD on GPU as an approximation — NO, changes the
   physics (torsion vs Cartesian sample differently); would fail Gate 3 and
   STATS_PLAN forbids changing what is measured.

Start with Gate 1 scope: reuse the rigidbody energy kernels, add the bonded and
dihedral-restraint terms, and get GPU energies = CNS energies for the same
flexref coordinates (dev pairs, like rigidbody parity). Only then tackle TAD.

## Gating (STATS_PLAN §5)
Primary: `fr_score_median`, `fr_lrmsd_median`, `fr_paired_dscore_median`
(score diff for models from the SAME rigidbody start — flexref records its
start, so this is a matched, low-variance test, unlike rigidbody's unmatched
L-RMSD that failed), `fr_paired_lrmsd_median` (distance, tested ≤ CPU's own).
The paired metrics should sidestep the RNG-stream dispersion that failed
rigidbody, IF the GPU starts each trajectory from the same seletop model.

## Noise arm (stage0)
`cpu_reseed` = baseline flexref_end runs on hpce705 (from original 02_seletop,
seeds +20000). 9/16 done at session 6 end; collect with
`runs/stage0_baseline/eval/scripts/collect_arms.sh flexref` once all 16 finish.

## Toppar caveat (carries over, matters MORE here)
This checkout's carbohydrate.param/.top differ from the 2026.5.0 install; CNS
protein BOND energy differs (458.807 vs 458.822 on PeNi4). Rigidbody didn't
score bonds; flexref DOES (bond/angle/impr/dihe are in the energy and the MD).
GPU flexref parity on bonded terms must use the reference toppar
(parity.TOPPAR) or it measures a parameter change, not a port.
