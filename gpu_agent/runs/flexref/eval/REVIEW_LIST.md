# flexref GPU port — what a scientist must review

Written by an AI agent; not yet reviewed by a human. Everything below is in
`src/haddock/modules/refinement/flexref/gpu/` (behind the flexref parameter
`gpu`, default false; CNS stays the default and the reference). Each item
says what the code does, what it must agree with, and how it was tested.
Tests live in `gpu_agent/runs/flexref/eval/scripts/` (`cnstad/` = against
the CNS binary or the readable reference implementation).

## 1. Energy terms and forces (AI-POLICY: energy terms)
| function | formula / behaviour | test |
|---|---|---|
| `forcefield.py`, `energy.py` (reference) | CNS bonded (bond, angle, dihedral incl. multi-term, improper), nonbonded with switching (ron/roff), INHIbit cap s = max(r², rmin²), 1-4 scaling, rdie elec, intra/inter weighting | `t_energy.py`: BONDED/NBALL/NBINTRA/NBINTER and NBALL gradient vs CNS on the same coordinates, 1e-9 |
| `batch_pot.BatchPotential.nonbonded` | same nonbonded formulas, batched pair lists (TAD: cross-rigid-group pairs; EM: pairs with ≥1 free atom) | `t_batch_pot.py` vs the reference: E 1e-11, F 1e-12, TAD wrenches 1e-13 (CPU and GPU) |
| `kernels_triton._pair_nb_kernel` | fused version of the above; symmetric lists, in-block segmented sums; padding lanes of the fixed-capacity buffers excluded from the force atomics (exact: they add zero) | `t_triton_nb.py` vs PyTorch path: fp64 6e-16, fp32 rel dF 5e-7 (interpret mode and GPU, incl. padded lists) |
| `batch_pot.BatchAIR`, `_air_tile_kernel` | ambiguous restraints, r^-6 sum, soft-square potential (rsw, asy, mrsw, masy, ceiling), per-model random-removal partition (npart) from the model's seed with CNS's RNG | `t_triton_nb.py` AIR rows; AIR energies in Gate 1 parity (240/240) |
| `batch_pot.BatchCDIH`, `ssdihed.py` | ssdihed=alphabeta restraints as protein-ss-restraints-alpha-beta.cns, incl. its quirks | `t_ssdihed.py`: 322/322 restraints identical to CNS's own list; CDIH energy 2.19966 vs CNS 2.19965 |
| `batch_pot.set_tad_subset` | TAD forces evaluate dihedral/improper terms not internal to one rigid group, and **bond/angle terms spanning groups** (a bond cut to open a loop changes length; its terms hold the loop closed as in CNS, which evaluates all terms) | `t_batch_pot.py` (D): with no loop, accelerations unchanged by bonds/angles (1e-12); LoGi1 GPU run: disulfide SG–SG 2.023–2.030 Å in 64/64 models |
| `surface.py` + rigidbody GPU surface | BSA and desolvation for the REMARKs (exact shortcut for non-interface atoms) | `t_surface.py` 3e-12 vs the full computation; BSA/desolv in Gate 1 |

## 2. Torsion-angle dynamics (AI-POLICY: docking algorithm)

The table describes the original validation revision. The subsequent
flexref builder uses CNS group numbering and chooses bases across the
remaining forest. Review `_number_groups`, `_cns_base` and `_ordered_bases`
with the [CPU evidence and integration checks](VELOCITY_REFERENCE.md#integration-of-cns-base-selection).
The largest-group rule below remains a diagnostic control.

Review `tad.reassign_plan` against the [reference-atom and weight checks](VELOCITY_REFERENCE.md#integration-of-reference-atoms-and-weights).
Review [stage driver integration](VELOCITY_REFERENCE.md#stage-driver-integration)
for the current single and batched paths. Both use CNS Cartesian draws
and the scalar projection. The generalized sampler below is historical.

| function | behaviour | test |
|---|---|---|
| `tad_topology.torsiontop_groups`, `_torsiontop_static`, `store5` | the fix groups of torsiontop.cns and the flexible-segment selections (flex_segment / _side / _back, flexauto) | trees vs CNS dumps (below) |
| `tad_topology.build_tree` | groups from fix groups split into bond-connected pieces, stiff dihedrals/impropers (k > kdihmax=23) rigid, terminal single-atom groups merged, trees rooted at the largest group of each body. **Loops** (disulfides): closed by cutting a joint, SG–SG bonds offered last; cut bonds do not count when merging terminal atoms. **Prolines**: ring N/CA/CB/CG/CD one rigid piece and Pro CA–C never a joint — an empirical rule from CNS probes with modified copies of torsiontop.cns (with any Pro fix group CNS freezes Pro ψ, without one it does not); the mechanism inside CNS was not identified | `t_tree_pair.py`: joint-for-joint IDENTICAL to CNS's tree dumps (no-MD topology setup) on 9 dev models × fle/side/back = 27 trees (LoGi1/sltY models 1, 13, 57, 211, 350 incl. the receptor disulfide and a backbone loop cut at GLN123 CA–C; PeNi4/ompC models 1, 77, 301). **Not verified**: loops entirely inside the flexible peptide (6 validation peptides are cyclic; SG–SG cut assumed) |
| `tad.py`, `batch_tad.TADBatch/Fast/Tree` | composite-rigid-body mass matrix about the world origin, Coriolis bias, generalized forces, Cholesky solve, RKN4 integrator, all atoms mass 100 (flexref.cns `mass=$Saprotocol.mass`) | `t_integ.py`: KE conserved 1e-12 (no force), Etot 3e-12 at small dt, h⁴ drift; `t_batch_tad.py`: batch == single-tree 1.5e-11; `t_tad_tree.py`: prefix-sum tree sums == dense products (M 2e-15, acc 4e-10 rel, 20 steps 1.5e-13 Å, CPU and GPU) |
| thermostat (`accelerations`, gamma(1−T0/T)u) | CNS tcoupling with fbeta=100 | measured relaxation x0.204/step vs CNS x0.203/step |
| Maxwell velocities (`maxwell_u_batch`) | u ~ N(0, kT M⁻¹) at each stage's start temperature | equipartition check; **known deviation**: CNS reassigns Cartesian Maxwell velocities and starts stages at very high T (erased in ~5–10 steps); not reproduced |
| `schedule.py` | per-cycle temperature, restraint-scale, kinter ramps, timestep×tadfactor | `t_schedule.py` endpoint invariants; read against sa_ltad_*.cns |
| `em.py`, `BatchZXCGR` | initial/final `minimize powell` (ZXCGR) over the flex_segment_back free atoms, read_data.cns soft-square defaults + CDIH scale 200 at the initial EM | `t_em_cns.py`/`t_zx_em.py`: free atoms 892 = CNS; E(start) exact; minimum −1103.8 vs CNS −1112.4, RMSD 0.012 Å |
| pair-list updates (`batch_md.stage`) | list cut 10.5 Å, checked every 4 steps, rebuilt beyond 0.5 Å displacement | violations counted (2 at 1.003 vs 1.0 Å in one 200-model run) |

## 3. Outputs (AI-POLICY: scoring)
| function | behaviour | test |
|---|---|---|
| `engine.header_lines`, `finish_batch` | print_coorheader.cns REMARK block: energies, rms-devs, violations, cross-validation, internal/binding energies, BSA, desolvation, HADDOCK score; orientation as flexref.cns | `t_remarks.py` vs CNS's own REMARKs on the same coordinates (rms-devs 3e-6 rel, violations exact, internal energies 0.005 kcal) |
| Gate 1 parity | GPU vs CNS energies on the same coordinates | 240 models, 2 dev pairs, every term within tolerance, r = 1.000 (`parity.md`) |

## 4. Known limitations
- Full trajectory fidelity and GPU graph execution remain unverified.
  Review the [shared partition correction](PARTITION_REFERENCE.md#implemented-correction)
  before validation. It covers working-set membership, the next velocity
  draw and reporting when random removal is disabled.
- Only the campaign's configuration is supported (two molecules, ambiguous
  restraints, ssdihed none|alphabeta, rdie, default protocol switches); other
  parameters raise NotImplementedError before any work.
