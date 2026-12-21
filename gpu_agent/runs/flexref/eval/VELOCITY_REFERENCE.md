# Flexref velocity reassignment review

AI-written technical specification for human scientific review. This is a
candidate revision of the GPU procedure. The original Gate 3 failure and
blocked ledger entry stand. No result in this document authorizes a run.

## Reference and scope

Use the CPU/CNS scripts at `3105ef38` under
`src/haddock/modules/refinement/flexref/cns/`. The GPU code reviewed here
is at `1d60d334`. Its velocity code matches the failed run's revision
`af718df`. The shared files `batch_pot.py`, `energy.py`, `kernels_triton.py`
and `parity.py` changed in the meantime. Compare implementations on the
same revision with identical inputs when isolating a velocity effect.
The score difference remains unexplained.

## What the reference scripts specify

In `flexref.cns`, lines 47–48, 240–241 and 260, the protocol assigns
mass 100 and friction coefficient 100 to every atom, then sets the model
seed. Preserve the order of operations that consume random numbers before
and during dynamics. Keep the original restraint selection, force terms,
integration settings and minimization steps.

Lines 387–449 condition each stage on its configured step count. A disabled
stage consumes no velocity draws. The four `sa_ltad_*.cns` scripts draw
the Cartesian components in three separate passes over all atoms, in
`vx`, `vy`, `vz` order, using `maxwell($bath)`. They request reassignment
on the first torsion dynamics call of each enabled stage. Later cycles of
that stage carry the velocities forward.

| Stage | Topology on entry | Bath for Cartesian draws | First dynamics call |
|---|---|---|---|
| `hightemp` | Build the flexible-segment tree | `tadhigh_t` | Single call at that bath |
| `cool1` | Reuse that tree, or build it if hot was skipped | `t1_init` | After the first cooling decrement |
| `cool2` | Reset any previous tree and build the side-chain tree | `t2_init` | After the first cooling decrement |
| `cool3` | Reset any previous tree and build the backbone tree | `t3_init` | After the first cooling decrement |

Reusing a topology still requires fresh Cartesian draws at the next stage.
Use the current coordinates for axes and frames. Preserve the reference
timestep factors, temperature coupling and restraint ramps. The transient
effective temperatures recorded in old runs are observations. Never use
them as target temperatures or introduce a fitted rescaling factor.

## What the GPU code does today

- `gpu/md.py::run_stage` and `gpu/batch_md.py::BatchFlexref.stage` initialize
  generalized velocities directly through `maxwell_u` and `maxwell_u_batch`.
  The schedule carries a first-cycle reassignment flag, but the drivers
  bypass the Cartesian mapping. Both paths construct trees per stage.
- `gpu/engine.py` seeds the batch generator with
  `seeds[0] * 7919 + len(chunk)`. Reordering or regrouping the same models
  can change a model's velocity draws. Preserve model identity and the
  reference random stream wherever reproducible. Test ordering and chunk
  boundaries independently of numerical projection.
- `gpu/tad.py` uses Å, ps and amu, with 418.4 amu Å²/ps² per kcal/mol.
  Confirm the CNS velocity dump convention before comparing values.
  Compare angular rates, velocities, kinetic energy and temperature at
  corresponding instants, accounting for the true degrees of freedom.

## Reconstructed behavior requiring independent evidence

`tad.reassign_plan` and `tad.cns_reassign` are Claude's preserved candidate.
The CNS scripts specify when reassignment occurs. They do not specify
the binary's internal projection. The reconstruction fits a rigid motion
to each base, then projects group angular velocities relative to their
parents onto joint axes in tree order. Its base translation is expressed
at the world origin. The special reference-atom choice for a single-atom
group depends on ordered bonds and affects the weight of the selected
child's joint atom.

The small-system mapping reported in [TAD_NOTES.md](TAD_NOTES.md) does
not establish the base selection rule for all components. In particular,
`tad_topology.build_tree` defaults to the largest group, breaking ties by
lowest index. A match of undirected joint sets alone cannot establish
the base, parent direction, atom order or reference weights. Check these
before interpreting a velocity mismatch. The older claim of equivalence
between direct generalized draws and CNS reassignment remains unverified.

## Evidence required before adopting a production change

1. Exercise synthetic rigid motions, branches, independent components,
   single-atom groups, rank-deficient fits and coordinate changes on CPU.
   Use analytical expected velocities. A self-consistency check cannot
   establish agreement with the CNS binary.
2. Confirm the provenance of any archived development traces, including
   binary and script versions, topology, model, seed, units and dump
   timing. Use only the development panel for subsequent comparisons.
   Agree on numerical tolerances from precision and units before inspecting
   the new comparison results. Keep campaign acceptance thresholds fixed.
3. With identical input Cartesian velocities, verify each supported tree
   against independent CNS output. Compare base selection, directed joints,
   projected atom velocities and the first integration steps. Record
   deviations per component and stage so aggregate agreement cannot mask
   an incorrect mapping. Unresolvable projection or seed differences require
   human scientific review before adoption.
4. Verify the single-model implementation before batching. Check disabled
   stages, topology reuse, fresh draws, carryover, random stream progression,
   padding, mixed trees, batch order and graph replay. Invalid input or
   non-finite output must stop the candidate path. Keep CPU as the default.
5. Preserve the historical verdict and charges. Any future revision needs
   a separate operator-approved ledger path and evidence directory. Do
   not reopen the old stage. Require a frozen candidate, independent
   review and authorized full validation before any new acceptance decision.
