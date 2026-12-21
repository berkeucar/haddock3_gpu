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

## Offline findings at checkpoint 1B-D2

**Production integration is blocked on the base selection rule.** A joint
connects two groups. Choosing the base determines which group's translation
and rotation are fitted first. Reversing the same joint can therefore change
the velocities of both groups. The historical `t_tree.py` and `t_tree_pair.py`
compared sorted atom pairs, losing this distinction.

The diagnostic uses the archived development topology dumps in
`dev/topo/inputs/topo_1.out`. It removes the recorded joint edges from the
bond graph, checks the resulting group numbers against the CNS links and
holds those groups fixed. It calls the production `build_tree` twice, once
with the recorded bases supplied through `base_pref` and once with its
default chooser. Each reference-directed edge must agree with the dump.
This isolates root choice from group construction. It cannot verify the
upstream grouping procedure.

| Archived topology | CNS bases | Default bases |
|---|---|---|
| 1 | 1, 56 | 1, 4 |
| 2 | 1, 80 | 1, 28 |
| 3 | 28, 121 | 1, 69 |

IDs are one-based, ordered by component. Four of six choices differ.
In topology 3 the first CNS base has 415 atoms and the default has 1,320.
Changing the tie-break between equal sizes cannot fix that case.

The separate 127-atom development probe includes Cartesian inputs and
outputs after one force-free step of 0.0000001 ps with temperature coupling
off. The replay uses identical input velocities, the existing scalar
reassignment code and the same one-step comparison point. It performs
no new random draws. The table gives maximum absolute Cartesian velocity
component differences in the archived velocity units.

| Root for the small probe | Archived Maxwell draw (R1) | All 381 Cartesian unit inputs |
|---|---:|---:|
| Recorded CNS root 55 | 9.94449 × 10⁻¹² | 8.61866 × 10⁻¹³ |
| GPU default root 3 | 84.1746 | 6.0806 |

These measurements support the reconstructed projection for this small
tree when the root is supplied. They do not validate the full-system map,
RNG, thermostat or production trajectories. The original binary version
has not been independently established from these private archives.
Neither the root nor the projection has been shown to cause the historical
score bias. The failed GPU revision drew generalized velocities directly.

### Reproduction

From this directory the first command uses synthetic inputs only. The
second also requires the original private development archive and prints
diagnostics only. Neither launches CNS, calls a scheduler or writes outputs.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -IB scripts/cnstad/t_reassignment_offline.py -v
python3 -IB scripts/cnstad/audit_reassignment.py
```

### Next scientific checkpoint

Establish the general CNS base rule from an authoritative reference or
controlled development probes. Include graphs with tied and unequal group
sizes and changes of numbering. Reserve independent development cases to
verify the rule, then compare full-system projections from identical
Cartesian inputs. Do not encode observed root IDs in production. Stop if
the evidence cannot distinguish candidate rules.

For a separate flexref revision the operator has allocated 12 additional
development attempts. Keep the original ten charges and validation intact.
The requested memory target is below 48 GB. Define its exact measurement
units in the prospective review before changing any frozen gate. Existing
limits, budgets and verdicts remain in force until that revision is set up.

### Base selection hypothesis for independent checks

The candidate in `scripts/cnstad/cns_bases.py` uses group sizes and an
undirected forest after loop cuts. Group numbers follow the first member
atom. The initial candidate is the last connected group of size at least
three across **all** remaining trees. If none qualifies, try the last
isolated group, then the last connected group of size at least two. The
diagnostic rejects isolated singletons and forests without a suitable base.

Scan the remaining groups in ascending order. Replace the candidate only
when **both** the member count and number of incident joints are at least
as large. Exact ties go to the later group. Remove the winning tree and
repeat. A second tree can therefore change the first tree's base, even
without any joint between them.

This hypothesis comes from inspecting the reference binary's topology
routine and the original development graphs. The unpermuted no-dynamics
archives for both pairs have already been inspected. Count them as
reproduction cases. For independent checks, swap the component order and
isolate the first component in each of those six forests. Also check the
previously unused development dumps for models 4, 7, 10 and 13 in
`dev/topo0/inputs`. Require exact equality of the ordered root list and
every directed joint including both endpoint atom IDs. Refuse missing or
ambiguous groups, cuts or traces. These are discrete identities and do
not change any campaign threshold.
