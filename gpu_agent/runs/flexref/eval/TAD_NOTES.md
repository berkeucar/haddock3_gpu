# flexref TAD reconstruction notes

Written by an AI agent; NOT yet reviewed by a human. Records how the
torsion-angle dynamics (TAD) of `flexref.cns` was reconstructed on the GPU
(`src/haddock/modules/refinement/flexref/gpu/tad.py`) and what has and has not
been verified. Companion to `DESIGN.md`. Per AI-POLICY.md this is exactly the
kind of work (docking integrator / dynamics) a scientist must inspect.

## What CNS does (dynamics torsion)

`sa_ltad_*.cns` run `dynamics torsion ... nstep=N timestep=dt` after
`torsiontop.cns` builds a torsion tree. The tree: rigid groups (sets of atoms
with no rotatable bond between them) linked by revolute joints; each connected
component has one **base group** with 6 free DOF, every other group adds one
torsion DOF about its in→out joint axis. Temperature is held by `tcoupling`
(a Berendsen-style velocity rescale via a friction `fbeta`). Timestep
dt = 0.002 × tadfactor; flexref tadfactor = 8 → dt = 0.016 ps.

## GPU model (tad.py)

Generalized coordinates q: per base a unit quaternion + centre of mass; per
joint a torsion angle θ. Generalized velocity u = (per base: ω, v_o in world
Plücker coordinates; per joint: θ̇). Equations of motion use the
composite-rigid-body mass matrix M(q) built from spatial inertias about the
world origin:
    M(q) u̇ = Q(q) − C(q,u) − γ(1 − T0/T) M u
Q = motion-subspace projection of atom forces; C = velocity-product (Coriolis)
bias; the γ term is the temperature coupling. Integrator: classical 4th-order
Runge–Kutta–Nyström on (q, q̇).

## Verified

1. **Torsion trees IDENTICAL to CNS** for all three stage topologies
   (fle/side/back) on dev model(s), joint-for-joint. Checked with
   `scripts/cnstad/t_tree.py` against CNS `message=all` tree dumps
   (`cnstree.py` parser). Requires the group-numbering fix (groups numbered by
   lowest member atom index = CNS order), committed in `tad_topology.py`.

2. **Energy/force parity 1e-9** (separate from TAD): `forcefield.py` + `energy.py`
   reproduce CNS BONDED/NBALL/NBINTRA/NBINTER and the NBALL gradient for the
   same coordinates (`scripts/t_energy.py`), using the reference toppar.

3. **cns_reassign velocity map** (Cartesian v → generalized u): reconstructed
   by probing the CNS binary with unit Cartesian velocities
   (`runs/flexref/dev/PeNi4/reas/`, ~100 probes) and claimed to reproduce CNS's
   map 64/64 rows on a peptide test system. **NOT re-verified this session on
   the full PeNi4 system** — the base-group selection rule for small trees is
   not yet pinned (see `t_base.py`: CNS picks a size-4 extremity group, ecc 28,
   not the centroid/largest). TREAT AS UNVERIFIED on the full system.

4. **Integrator mechanics — internal consistency** (`scripts/cnstad/t_integ.py`,
   dev model 1, back-mode tree, 3542 atoms, ndof 125):
   - zero force, γ=0: total KE conserved to ~1e-12 on 795 kcal/mol over the run
     (machine precision) → M(q), Coriolis C, and RKN4 are mutually consistent
     for free multibody motion.
   - full force field (bonded+nonbonded), γ=0: Epot↔Ekin exchange correctly and
     Etot is conserved to rel 3e-12 at dt=1e-4, with drift growing ≈h⁴
     (dt 1e-3→1.8e-5, 4e-3→6e-3, 1.6e-2→1.0 kcal over 20 steps) → the
     generalized-force projection Q is consistent with the mass matrix, and the
     scheme is 4th order and stable at the real flexref timestep (0.016 ps).

## NOT yet verified (the open work)

- **Integrator vs CNS**: the GPU integrator has only been checked for internal
  energy conservation, NOT against CNS's actual trajectory. CNS's exact RKN
  variant, its tcoupling constants (fbeta, how T0/T enters), and whether it
  freezes/handles the base translation the same way are assumed, not measured.
  Next concrete step: give CNS a known initial velocity, dump its first few
  dynamics steps with `cnsrun.py`, map that velocity through `cns_reassign`,
  and compare the GPU's first steps before chaotic divergence.
- **EM**: BUILT 2026-12-16 in `gpu/em.py` (powell = Polak-Ribiere CG + strong-
  Wolfe line search; `MDPotential` = the full EM force field). Internal physics
  verified (`scripts/cnstad/t_em.py`, no CNS): force = -dE/dx to 1e-7; monotone
  descent; recovers from a 1e5 kcal clash to the same minimum, grad_rms down
  ~3000x. NOT YET checked against CNS's actual `minimize powell` output on a
  dev model (needs a CNS run; deferred until the baseline frees hpce705 cores).
  CDIH/ssdihed restraints not yet reconstructed (empty in the check).
- **Schedule**: temperatures, step counts, and the restraint-scale ramps of the
  four TAD stages (hot + cool1/2/3) and the re-build of flex_segment/torsiontop
  between stages are in flexref.cns but not yet wired into a GPU driver.
- **Thermostat / initial velocities**: CNS draws initial velocities from its RNG
  at the set `seed`; the GPU cannot reproduce that stream (rigidbody finding).
  flexref gating is designed around PAIRED metrics from the same rigidbody start
  to tolerate this, but it means the GPU path is statistically—not
  bit—equivalent, and the stage0 noise margin must absorb the velocity-RNG
  variance.

## Protocol driver spec (extracted from flexref.cns + defaults.yaml, 3105ef38)

The GPU driver must reproduce this schedule per model. Gating is STATISTICAL
(Gate 3 paired metrics vs CPU within stage0 noise), NOT bit-for-bit: the
Maxwell initial velocities are drawn from CNS's RNG, which the GPU cannot
reproduce, so GPU trajectories are ensemble-equivalent, not identical. Gate 1
is energy parity only (already met, p.csv).

Defaults (dev/validation config, STATS_PLAN §2: sampling_factor=1, ssdihed=
alphabeta, npart=2): timestep 0.002, tadfactor 8, fbeta 100, tempstep 50.

Order (flexref.cns):
0. Initial EM: flex_segment_back tree, `minimize powell nstep=200 drop=10`.
1. Stage 1 hot (sa_ltad_hightemp): flex_segment (fle tree), torsiontop. If
   nfle>0 tadfactor→min(4,8)=4 ⇒ dt=0.008 ps. bath=2000 K, 500 steps, ONE
   `dyna tors` call, reassign=TRUE (maxwell Cartesian v → torsion u via
   cns_reassign), tcoupling=true temperature=bath. Restraints: unambig/ambig/
   hbond=10, dihedral scale 5, rswi/mrswi/asy/masy = *_hot (0.5/?/1.0/-1.0).
2. Stage 2 cool1 (sa_ltad_cool1): same fle tree (reused), tadfactor stays 4 ⇒
   dt=0.008. ncycle=10; per cycle calcsteps=500/10=50. Temp ramps 2000→500
   (tempstep=(t1_init-t1_final)/ncycle). Restraints ramp over cycles: unambig/
   ambig GEOMETRIC hot→cool1 factor^(1/ncycle); asy/masy LINEAR add; kinter
   linear inter_init_rigid→inter_fin_rigid; dihedral scale 5. reassign=FALSE.
3. Stage 3 cool2 (sa_ltad_cool2): `dyna tors topo reset`, flex_segment_side
   (side tree), torsiontop, tadfactor=1 ⇒ dt=0.002. 1000 steps, ncycle=10
   (100/cycle). Temp 1000→50. unambig/ambig→50, dihedral→50. Intermolecular
   ramps sinter_cool2 0.001→1.0.
4. Stage 4 cool3 (sa_ltad_cool3): `dyna tors topo reset`, flex_segment_back
   (back tree), torsiontop, tadfactor=1 ⇒ dt=0.002. 1000 steps, ncycle=10.
   Temp 1000→50. unambig/ambig=50, dihedral→200. sinter_cool3 0.05→1.0.
5. Stage 5 final EM: flex_segment_back, fix all but flexible seg, `minimize
   powell nstep=200 drop=10`, then unfix, calc_free-ene, print REMARKs, write.

Each `dyna tors` is torsion-angle MD with Berendsen tcoupling at the cycle
temperature; the GPU γ(1-T0/T) term (fbeta=100) is the GPU equivalent — verify
it reproduces CNS's temperature-holding behaviour on a short probe.

Still MISSING for the driver, in build order (validate each against CNS /
physics as hpce705 frees up after the baseline, ~Dec 17):
- powell EM on GPU (Cartesian-space minimiser; rigidbody used ZXCGR — different
  routine, different convergence criterion; check it).
- the cycle stepper (temp + restraint-scale + kinter ramps, per-stage trees,
  `topo reset` between stages). [NEXT build item]
- the tcoupling thermostat verification (does GPU hold T like CNS?).
- draw initial torsion-space velocities from the right (Maxwell) distribution
  at bath T directly on GPU — cns_reassign is only needed for a deterministic
  CNS-vs-GPU trajectory check, not for production.
- model output in the CNS REMARK/io.json format (reuse rigidbody surface code).

## For human review

- `tad.py`: the EoM (mass matrix `mass_matrix`, Coriolis `crm`/`crf`/`accelerations`,
  RKN4 `rkn4_step`), the Plücker velocity conventions (`u_from_ydot`/`ydot_from_u`),
  and the temperature-coupling term. Verified only by energy conservation.
- `tad.py::cns_reassign` / `reassign_plan`: the Cartesian→torsion velocity map
  and the single-atom-group reference rule — reverse-engineered, unverified on
  the full system.
- `tad_topology.py::build_tree` base-group selection.
- `em.py::MDPotential` — the EM energy assembly (which terms are active, the
  igroup intra=1/inter=kinter nonbonded weighting, that BSA/desolv are excluded
  from the minimised energy) and `free_atom_mask` (the CNS fix selection). Terms
  come from the already-checked `energy.py`; the ASSEMBLY/selection is the new
  AI-written logic to review. Verified only by internal consistency so far
  (t_em.py); the CNS `minimize powell` parity is the outstanding cross-check.
- `em.py::powell_minimize` / `_strong_wolfe` / `_zoom` — the minimiser. Standard
  numerical CG, not a physics formula, but review that it faithfully stands in
  for CNS `powell` (Gate 3 is statistical, not a bit match of the search path).
