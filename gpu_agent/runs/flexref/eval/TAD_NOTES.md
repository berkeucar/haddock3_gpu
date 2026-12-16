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
- **EM**: flexref's `minimize powell nstep=200` (EM before and after TAD) is not
  implemented on GPU (rigidbody used ZXCGR/conjugate-gradient; powell differs —
  its convergence criterion must be checked separately).
- **Schedule**: temperatures, step counts, and the restraint-scale ramps of the
  four TAD stages (hot + cool1/2/3) and the re-build of flex_segment/torsiontop
  between stages are in flexref.cns but not yet wired into a GPU driver.
- **Thermostat / initial velocities**: CNS draws initial velocities from its RNG
  at the set `seed`; the GPU cannot reproduce that stream (rigidbody finding).
  flexref gating is designed around PAIRED metrics from the same rigidbody start
  to tolerate this, but it means the GPU path is statistically—not
  bit—equivalent, and the stage0 noise margin must absorb the velocity-RNG
  variance.

## For human review

- `tad.py`: the EoM (mass matrix `mass_matrix`, Coriolis `crm`/`crf`/`accelerations`,
  RKN4 `rkn4_step`), the Plücker velocity conventions (`u_from_ydot`/`ydot_from_u`),
  and the temperature-coupling term. Verified only by energy conservation.
- `tad.py::cns_reassign` / `reassign_plan`: the Cartesian→torsion velocity map
  and the single-atom-group reference rule — reverse-engineered, unverified on
  the full system.
- `tad_topology.py::build_tree` base-group selection.
