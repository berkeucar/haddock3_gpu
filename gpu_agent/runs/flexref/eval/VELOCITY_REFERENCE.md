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
The score difference remains unexplained. The earlier checkpoints below
describe their respective revisions. See [stage driver integration](#stage-driver-integration)
for the current implementation and remaining review items.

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

## Velocity handling at the original checkpoint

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

The original candidate used Claude's `tad.reassign_plan` and `tad.cns_reassign`.
The CNS scripts specify when reassignment occurs. They do not specify
the binary's internal projection. The reconstruction fits a rigid motion
to each base, then projects group angular velocities relative to their
parents onto joint axes in tree order. Its base translation is expressed
at the world origin. The special reference-atom choice for a single-atom
group depends on ordered bonds and affects the weight of the selected
child's joint atom.

The small-system mapping reported in [TAD_NOTES.md](TAD_NOTES.md) does
not establish the base selection rule for all components. In particular,
`tad_topology.build_tree` originally chose the largest group, breaking ties by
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

**The diagnostic now predicts the CNS bases on the tested development
graphs.** At this checkpoint production used its original default. A joint
connects two groups. Choosing the base determines which group's translation
and rotation are fitted first. Reversing the same joint can therefore change
the velocities of both groups. The historical `t_tree.py` and `t_tree_pair.py`
compared sorted atom pairs, losing this distinction.

The diagnostic uses the archived development topology dumps in
`dev/topo/inputs/topo_1.out`. It removes the recorded joint edges from the
bond graph, checks the resulting group numbers against the CNS links and
holds those groups fixed. The investigation at `3cdf4811` supplied recorded
bases through `base_pref`. The replay at `ddac1e3e` instead predicts the
bases from the undirected graph before comparing them to the trace. It
also exercises the original largest-group chooser as a control. Each
predicted directed edge must agree with the dump.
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
| Predicted and recorded CNS root 55 | 9.94449 × 10⁻¹² | 8.61866 × 10⁻¹³ |
| GPU default root 3 | 84.1746 | 6.0806 |

These measurements support the reconstructed projection for this small
tree using the predicted root. They do not validate the full-system map,
RNG, thermostat or production trajectories. The original binary version
has not been independently established from these private archives.
Neither the root nor the projection has been shown to cause the historical
score bias. The failed GPU revision drew generalized velocities directly.

### Base selection hypothesis for independent checks

The candidate in `scripts/cnstad/cns_bases.py` uses group sizes and an
undirected forest after loop cuts. These initial checks assumed first-member
numbering, which holds for the development archives. See the CNS group
numbering results below for interleaved atoms.

The initial candidate is the last connected group of size at least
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

### CPU reference results

The selection rule and exact comparison criteria were committed in
`d11c16a1` before testing the reordered and isolated components and the
additional development models. The reference harness in `ddac1e3e`
checks the local Linux CNS executable against the SHA-256 digest of
`3105ef38:src/haddock/cns/bin/x86_64-linux.bin`. The private input
fingerprints are pinned in the harness.

The probes retain the two development pairs' atom numbering, bonds and
group partitions from the archived topology dumps. The harness removes
only explicitly reported loop cuts. CNS receives numbered graphs with
dummy fields and synthetic coordinates. It receives no recorded roots,
joint directions, molecular coordinates or archived commands. Forces are
disabled and the step count is zero. This isolates base selection after
group construction. These runs cannot verify how CNS originally assigned
the groups or selected the loop cuts.

During setup, missing coordinates produced invalid numerical output even
with a successful process exit. Forcing adjacent terminal groups also
merged some groups. Those exploratory results were discarded. The checks
now reject CNS errors, non-finite values, incomplete dumps, changed group
membership and missing or reversed joints. The expected initial velocity
warning is permitted for a zero-step graph check.

All **18 CPU graph checks** matched exactly across **30 ordered base
choices and 1,962 directed joints**. The table uses one-based IDs in
CNS output order. Each control renumbers the retained atoms and groups.

| Development archive | Topology | Original | Components swapped | First component alone |
|---|---|---|---|---|
| PeNi4 model 1, no dynamics | 1 | 56, 1 | 55, 60 | 1 |
| | 2 | 1, 79 | 60, 55 | 1 |
| | 3 | 28, 111 | 60, 55 | 1 |
| LoGi1 model 13, no dynamics | 1 | 92, 1 | 91, 125 | 1 |
| | 2 | 1, 164 | 125, 91 | 1 |
| | 3 | 143, 234 | 267, 91 | 143 |

PeNi4 topology 3 distinguishes the rules. Its first component selects
group 28 with the other component present and group 1 when isolated.
Swapping the components also selects the original group 1, now numbered
60. Neither the component's internal bonds nor its group sizes changed.
A chooser that sees just one component at a time cannot explain this.

All 12 additional archived topologies matched, including 24 ordered bases
and 1,094 directed joints. Several models share identical topologies.
These counts describe comparisons and do not measure statistical power.
The two-member fallback has only synthetic regression coverage. The
observations support the rule on these forests without establishing every
possible CNS edge case.

### Reproduction

Run from this directory. The first three commands after the environment
setup exercise synthetic tests. The last two read private development
archives. None launches CNS or accesses the scheduler.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -IB scripts/cnstad/t_cns_bases_offline.py -v
python3 -IB scripts/cnstad/t_probe_bases_offline.py -v
python3 -IB scripts/cnstad/t_reassignment_offline.py -v
python3 -IB scripts/cnstad/audit_reassignment.py
python3 -IB scripts/cnstad/probe_bases.py
```

The separately authorized reference command was
`python3 -IB scripts/cnstad/probe_bases.py --cns`. It adds the 18 bounded,
single-threaded CPU checks in temporary directories under the private
development archive. It requires the paused checkout.

### Scientific checkpoint after the initial CPU controls

At this checkpoint the candidate remained in diagnostics pending review.
The builder stored components in first-member order. The audit checked CNS
selection order separately, then verified each predicted base and all
directed joints in the builder. Integration required choosing bases across
the whole forest before traversal and preserving the mapping between base
order and generalized velocity slots. The control results alone could
not establish equivalence of full-system velocity assignments.
Agree on units, dump timing and numerical tolerances before comparing
identical Cartesian inputs through projection and the first step on the
full development trees. The cause of the prior Gate 3 failure remains open.

For a separate flexref revision the operator has allocated 12 additional
development attempts. Keep the original ten charges and validation intact.
The requested memory target is below 48 GB. Define its exact measurement
units in the prospective review before changing any frozen gate. Existing
limits, budgets and verdicts remain in force until that revision is set up.

### Full-system velocity comparison protocol

This is a CPU-only numerical diagnostic for human review. The following
choices are fixed before comparing full-system velocities. They define
when to investigate a numerical discrepancy. They confer no scientific
acceptance and change no campaign gate.

- Use both original development models and all atoms in MTF order. Pin
  the original coordinate files as well as the graph inputs and reference
  executable. Use the six previously checked group partitions, explicit
  loop cuts and bond ordering. Require identical groups, directed joints,
  base choices and degrees of freedom for every comparison.
- Test four separate Cartesian inputs per model. Use the first topology
  twice at 2,000 K and the side and backbone topologies once each at
  1,000 K. Use fixed diagnostic seeds 7243 through 7246, respectively,
  for independent inputs at the same geometry. Use mass 100 amu and
  the CNS x, y, z Maxwell draw order. Supply the actual CNS Cartesian
  draws to the candidate in float64. This does not test production seed
  progression, stage carryover or topology generation.
- Compare projection with a CNS reassignment call at zero timestep,
  checking that coordinates do not move. Independently repeat from the
  same initial state for one 0.0000001 ps step, matching the small archived
  probe. Disable forces, thermostat and periodic removal of translation
  and rotation. Check both coordinates and velocities immediately after
  each call. Require identical starting draws for both calls.
- Report maximum absolute Cartesian errors separately for each component,
  stage and observation. Investigate any velocity difference over
  10⁻⁸ Å/ps or position difference over 10⁻¹⁰ Å. These are conservative
  roundoff alerts for float64 fits and frame transforms on thousands of
  vertices. The velocity alert allows roughly three orders of magnitude
  above the small-probe error. Compare kinetic energy and effective
  temperature from the two velocity arrays with the same unit conversion
  and degrees of freedom, with a relative alert of 10⁻⁹. Temperature is
  derived from the energy and provides no independent evidence.
- Reject non-finite, incomplete or ambiguous observations. Check that
  the comparison detects a wrong base. Report a failed diagnostic with
  its original measurements. Do not fit a correction or adjust an alert
  after seeing the comparisons.

### Full-system comparison results

**Scientific alarm.** Five of the eight development inputs exceeded the
velocity alert at projection, before any integration. The discrepancy
persists after one force-free step. The current scalar reconstruction
is unsuitable for production integration pending review. This finding
does not establish the cause of the historical score difference.

The protocol was recorded in `4ac00435` and the diagnostic in `f221e10f`.
Both models used their original coordinates with all 3,542 and 6,469
vertices, respectively. The six graph partitions and bonds were held
fixed as in the base audit. Each of the 16 CNS calls matched the predicted
bases, directed joints, atom membership and expected degrees of freedom.
Within every pair of calls the starting coordinate and Cartesian velocity
arrays were identical. The two wrong-base controls differed from the hot
reference by 71.33 and 65.73 Å/ps respectively. The follow-up isolated the
effect of changing the base with the same candidate projection. The changes
were 71.33 and 42.74 Å/ps respectively.

Each velocity column is the largest absolute component error in Å/ps
for that part of the model. A and B follow the two input files in order.
The last column is the larger of the two component-relative kinetic
energy errors at projection. The full-system total can mask a discrepancy
in one part. For example, in LoGi1 cool3 the relative energy error of B
is 10.61% and that of the combined model is 0.23%.

| Input | DOF | A projection | B projection | A after step | B after step | Max relative KE error |
|---|---:|---:|---:|---:|---:|---:|
| PeNi4 hot | 70 | 1.26e-15 | 7.55e-13 | 1.25e-15 | 8.35e-13 | 1.68e-14 |
| PeNi4 cool1 | 70 | 9.16e-16 | 1.53e-12 | 8.60e-16 | 2.22e-12 | 1.71e-14 |
| PeNi4 cool2 | 93 | 2.10e-13 | 9.13e-13 | 1.87e-13 | 9.13e-13 | 4.53e-14 |
| PeNi4 cool3 | 125 | **43.9943** | 6.74e-13 | **43.9943** | 3.81e-13 | 20.16% |
| LoGi1 hot | 135 | 9.71e-16 | **70.4427** | 9.99e-16 | **70.4427** | 0.224% |
| LoGi1 cool1 | 135 | 1.53e-15 | **59.6125** | 1.53e-15 | **59.6125** | 4.06% |
| LoGi1 cool2 | 207 | 3.40e-13 | **46.1065** | 3.61e-13 | **46.1065** | 12.52% |
| LoGi1 cool3 | 277 | 2.21e-12 | **17.8985** | 3.35e-12 | **17.8985** | 10.61% |

The largest position differences were 2.07e-12 Å or less at projection
and 7.04e-6 Å after the step. The latter is consistent with the velocity
error times the timestep. The largest relative kinetic energy and derived
temperature errors were both 20.16%. No alert threshold was changed.

The harness saves four signed digits per value through temporary
three-decimal CNS coordinate fields, then reconstructs the vectors in
float64. On an 11-vertex synthetic graph the bulk snapshots agreed with
direct per-vertex CNS display at 12 decimal places to within 5e-13.
The original registers are restored after every snapshot. No raw geometry
or velocity files are committed.

For the synthetic measurement tests, run
`python3 -IB scripts/cnstad/t_velocities_offline.py -v`. The authorized
reference command was `python3 -IB scripts/cnstad/probe_velocities.py --cns`
with the CPU environment above. It reports both components and the whole
system at both observation times. It exits unsuccessfully on an alarm.

### Where the projection diverges

An additional projection-only check reproduced the five alarms. The base
motions agreed for every input. A separate least-squares fit recovered
each group's angular velocity from its projected vertices and the adjacent
joint endpoints. Points on a joint axis share the same velocity in both
connected groups. Including them makes the rotation of a single-vertex
group observable here. The diagnostic rejects underdetermined fits or
inconsistent velocities.

For each group, compare the component of its angular velocity along the
incoming joint axis. In the candidate recurrence the parent contribution
along this axis cancels, so downstream motion alone cannot explain a
discrepancy in this component. The table lists every group exceeding
10⁻⁸ rad/ps in this exploratory check. IDs are one-based within a topology.

| Input | Branches with a single vertex | Adjacent child groups with a local discrepancy |
|---|---|---|
| PeNi4 cool3 | 29 | 32 |
| LoGi1 hot and cool1 | 97, 100, 108 | 98, 99, 103, 109, 110 |
| LoGi1 cool2 | 169, 172, 180 | 170, 171, 175, 181, 182 |
| LoGi1 cool3 | 239, 242, 250 | 240, 241, 245, 251, 252 |

In all 13 affected branch observations the candidate used one of two
children as the second point of the local fit. Using the other child
in an isolated two-point calculation reproduced the CNS axial rotation
to within 1.38e-13 rad/ps. The same branches recur across inputs.
This post-hoc comparison supports a reference-vertex selection discrepancy.
It does not establish a general CNS selection rule. The selected vertex
also affects the weight of the joint atom in the child's fit. No choice
from this comparison was substituted into the measured candidate.

For reproduction the projection-only command adds `--localize` to the
CPU reference command above. Both diagnostics retain their failure exit.
All 22 synthetic tests across the four offline test files passed.

**Review boundary.** Keep production integration blocked. The next
investigation should distinguish child selection and weighting with
controlled numerical branches, independently varying numbering, bond
order, orientation and child sizes. Freeze a proposed rule before an
independent comparison. Keep the original failure and these measurements
intact. A change to the scientific implementation requires human review.

### Reference vertex and weight hypothesis

In exploratory zero-time CNS calls, reversing the two endpoints of a
bond left the observed choice unchanged. Reordering entire bond records
could change it. One-vertex children took precedence in mixed branches.
Right triangles placed perpendicular to their incoming axes separated
the effect of the joint vertex's weight from the inherited rotation.
The inferred weight relative to the other two points was 0.5 on the
selected child and 1 on the other. Reversing the two child records
exchanged these values.

The proposed diagnostic rule in `scripts/cnstad/reference_atoms.py` uses
only the directed tree and the ordered MTF bonds. For each single-vertex
group choose the last singleton child in bond record order if one exists.
Otherwise choose the last child in that order. Use its joint endpoint as
the second point. Share its weight equally across the two groups. Keep
other weights at one. A two-point minimum-norm rotation alone cannot
identify the relative weights of its two points. Check both the CNS
topology coefficients and the observable velocities.

Before testing this rule on the development panel, fix these checks.

1. Exercise fresh numerical graphs with two or three children, changed
   sizes, record ordering, endpoint orientation and whole-group numbering.
   Compare point choice, coefficient labels and projected velocities.
   Include an independent analytical check of both triangle weights.
2. Check the per-link coefficients of both development archives and the
   additional four models kept separate in the base audit. The proposed
   rule must predict the coefficients exactly without using them as inputs.
3. Repeat the original eight comparisons at projection and after one
   force-free step with the same inputs and alerts recorded in `4ac00435`.
   Keep the old plan as a control. For independent draws use diagnostic
   seeds 12401, 12402 and 12403 at projection on the three distinct
   topologies of each model. Preserve all prior measurements and verdicts.

**Separate numbering concern.** Interleaving vertices of three equally
sized eight-vertex groups around one singleton produced different physical
bases in four of ten synthetic permutations. The first-member numbering
assumption is unsafe for arbitrary interleavings. Keep the exact topology
checks in force and report this separately from the reference rule.

### Reference selection and weighting results

The rule pinned in `1efcde77` accounted for all five prior projection
discrepancies on the two development systems. The CPU harness in
`25042e59` passed a separate point-and-weight plan to the preserved
scalar projection. The original plan still reproduced the same five
alarms at both observation times. No production algorithm changed.

**Independent checks.** All 32 synthetic branch controls matched the
reference. These used new geometries and draws, two or three children,
reordered and reversed bond records and permutations of whole groups.
The largest velocity difference was 1.87e-12 Å/ps or less. The triangle
check inferred the shared and unshared weights from the measured
rotation, independently of the candidate fitter. The inferred values
were within 1e-13 of 0.5 and 1.0 respectively. Swapping the records
exchanged which child received the half weight.

All 1,929 directed links in the 18 archived topologies agreed with both
CNS coefficients and with the choice of shared endpoint. The audit
matched the tree, chain and link numbers to each child. The coefficients
were read only for checking the independently constructed plan.

| CNS incoming coefficient | CNS outgoing coefficient | Links |
|---:|---:|---:|
| 0.5 | 0.5 | 534 |
| 0.5 | 1.0 | 494 |
| 1.0 | 0.5 | 494 |
| 1.0 | 1.0 | 407 |

**Full-system CPU comparisons.** The table shows the largest absolute
velocity component error in Å/ps across both parts of each model.
There were 16 original observations and six fresh projections. The
fresh draws use one seed per topology. Hot and cool1 share a topology.

| Input | Projection | After one step | Fresh projection |
|---|---:|---:|---:|
| PeNi4 hot | 7.25e-13 | 9.24e-13 | 1.16e-12 |
| PeNi4 cool1 | 1.55e-12 | 2.20e-12 | Shared with hot |
| PeNi4 cool2 | 8.92e-13 | 9.38e-13 | 1.12e-12 |
| PeNi4 cool3 | 6.15e-12 | 4.31e-12 | 9.02e-12 |
| LoGi1 hot | 2.47e-12 | 2.20e-12 | 2.25e-12 |
| LoGi1 cool1 | 5.02e-12 | 5.07e-12 | Shared with hot |
| LoGi1 cool2 | 1.61e-12 | 2.01e-12 | 2.01e-12 |
| LoGi1 cool3 | 2.23e-12 | 3.28e-12 | 3.44e-12 |

Across the 22 observations, maximum position error was 2.07e-12 Å or
less. The largest relative errors for kinetic energy and derived
temperature were below 8.83e-14. Every component stayed within the
predeclared alerts. These comparisons cover force-free projections and
one tiny step with fixed partitions. They do not verify production
trajectories, explain the historical score failure or change that verdict.

### Remaining numbering alarm

The separate negative control uses three tied eight-point paths attached
to a single junction. It shuffles the 25 atom IDs with seeds 0 through 9
and varies the junction bond order. All ten have the same physical joint
partition after accounting for the permutation. In seven cases the CNS
group labels differed from first-member ordering. In four of those cases
(seeds 0, 1, 4 and 8) the choice of physical base also differed. For seed
0 both computations print root ID 3, but CNS gives that ID to a different
group. Checking the actual joint endpoints exposes the mismatch.

The numbering control reports the conflict and exits unsuccessfully.
It does not remap inputs to make the projection checks pass. Neither
development pair encountered this conflict. Resolve CNS group numbering
before generalizing the base rule to arbitrarily interleaved inputs.
Keep integration blocked pending scientific review.

The additional offline tests are in `scripts/cnstad/t_reference_atoms_offline.py`.
Running `python3 -IB scripts/cnstad/probe_references.py` with the CPU
environment above checks only the development archives. The explicitly
authorized CPU checks used the same command with one option at a time.
`--controls-cns` runs synthetic branches, `--dev-cns` runs the development
comparisons and `--numbering-cns` reproduces the separate numbering alarm.

### CNS group numbering hypothesis

The earlier first-member assumption misses how CNS merges partially
labelled groups. Inspection of the pinned binary's `getpntr_` routine
and eight controlled comparisons support the following rule. The
diagnostic starts with a fixed partition of the atoms into rigid groups
and the ordered bonds after loop cuts. It ignores the partition's label
values except to determine which bonds are internal.

1. Visit atoms in ascending index order. Assign the next provisional
   label to an atom only if it has no label yet.
2. Visit its higher-index rigid neighbors in MTF bond record order.
   An unlabelled neighbor inherits the current atom's label. When the
   neighbor already has a label, every atom carrying the current label
   adopts that neighbor's label. Use the updated label for the next bond.
3. Compact the surviving provisional labels in increasing order. Use
   these final numbers for base selection, including ties.

In the controlled example, atoms 1 and 3 had already assigned distinct
labels to atoms 5 and 6. Atom 4 joined these two pieces. Visiting 5 then 6
retained the label from 3. Reversing the records retained the label from
1. Reversing either bond's endpoints left that result unchanged. A
separate group containing atom 2 made the difference observable.

**Checks fixed before independent comparisons.** Reproduce the ten
original interleavings and the eight record-order controls. Then use
32 new synthetic permutations with seeds 110–141, varying path sizes,
branches, internal cycles, record order and orientation. Check all 18
archived development topologies and six fresh zero-step topology dumps
for the original two development models. Require exact agreement of
group numbers, ordered roots, physical root membership, directed joint
endpoints and sharing coefficients. Predict from the input graph before
comparing with the reference. Keep the previous numbering diagnostic as
a negative control. No numerical threshold changes are involved.

### CNS group numbering results

The rule pinned in `d16532f0` resolved the numbering alarm on all tested
graphs. The CPU diagnostic in `f0f6f16c` matched CNS exactly on labelled
group membership, ordered base IDs and their member atoms, directed joint
endpoints and both printed sharing coefficients. The last two columns
count comparisons where the earlier first-member rule gave different
labels or chose a different physical base.

| Comparison | Graphs | Groups | Bases | Joints | Old label errors | Old base errors |
|---|---:|---:|---:|---:|---:|---:|
| Original interleavings | 10 | 40 | 10 | 30 | 7 | 4 |
| Bond order and orientation | 8 | 24 | 8 | 16 | 4 | 4 |
| New permutations | 32 | 136 | 32 | 104 | 9 | 5 |
| Archived development | 18 | 1,965 | 36 | 1,929 | 0 | 0 |
| Fresh development | 6 | 847 | 12 | 835 | 0 | 0 |
| **Total** | **74** | **3,012** | **98** | **2,914** | **20** | **13** |

The six fresh comparisons revisit three fixed partitions on each of the
two development models. These totals count comparisons, including repeats.
The diagnostic reconstructs observed group IDs from the atoms at the ends
of CNS joints. One isolated group can be identified by elimination. With
multiple isolated groups the dump is ambiguous and the check refuses it.

From this directory, with the CPU environment above, run the synthetic
tests and archive check with

```sh
python3 -IB scripts/cnstad/t_numbering_offline.py -v
python3 -IB scripts/cnstad/t_probe_bases_offline.py -v
python3 -IB scripts/cnstad/probe_numbering.py
```

The authorized CPU run added `--cns` to the last command for 50 synthetic
and six development topology probes with zero integration steps. The older
`probe_references.py --numbering-cns` still fails by design on the original
negative control.

That investigation covered fixed partitions after loop cuts. Production
code was unchanged at the end of the investigation (`8a5b505b`).

### Integration of CNS group numbering

In `1bdfdddb`, the opt-in flexref implementation assigns zero-based CNS
group IDs inside `gpu/tad_topology.py::build_tree`. Both the single-model
and batch paths use this builder. It numbers the final partition after
loop cuts and terminal merges, before building adjacency, choosing bases
or assigning parents and joint endpoints. Neighbor lists retain MTF record
order. The audit now checks the returned IDs directly against the rule
pinned in `d16532f0`. It no longer translates the returned tree.

The CPU-only integration checks gave the following results.

- All 41 offline tests passed. The native builder matched the pinned rule
  on all 50 synthetic cases above. The earlier numbering still produced
  the expected 20 label and 13 physical base discrepancies under the
  diagnostic base rule. An independent literal implementation of global
  label replacement agreed on 1,088 additional random graphs.
- The tests cover bond order and orientation, splits, merges, loop cuts,
  invalid graphs and index consistency in single and padded batch trees.
- The 18 archived development comparisons matched 1,965 labelled groups,
  36 bases and 1,929 directed joints with sharing coefficients using the
  diagnostic base and reference rules. With the production default base
  policy, every tree field on those fixed partitions was identical to
  `8a5b505b`. The integration check reused archived evidence. It launched
  no new CNS or GPU runs.

From this directory with the CPU environment above, reproduce the suite
and the archive checks with

```sh
python3 -IB -m unittest discover -s scripts/cnstad -p 't_*_offline.py'
python3 -IB scripts/cnstad/probe_numbering.py
python3 -IB scripts/cnstad/probe_bases.py
python3 -IB scripts/cnstad/probe_references.py
```

### For human review

Review the directed merges and compaction in `_number_groups` against
the CNS evidence above. The numbering revision still chose the largest
group per component and broke ties by lowest ID. A changed ID could
therefore change the physical winner of a tie.

### Integration of CNS base selection

In `43fd9918`, the opt-in flexref tree builder applies the rule from
`d11c16a1` after numbering and loop cuts. For each base, `_cns_base`
scans every remaining group. `_ordered_bases` removes the selected
component and repeats. Both `Tree.bases` and the traversal use selection
order. This determines the base slots in single-model and batched trees.
The audit calls the native builder without a callback and checks the
ordered list directly. An explicit callback preserves the original
largest-group policy for negative controls.

**Offline checks.** At this revision the commands from the preceding
integration section covered 48 tests. All passed, including 288
random forests checked against the pinned diagnostic, component swaps,
fallbacks, exact ties, directed endpoints, a velocity negative control
and reordered CPU batches with different numbers of bases and joints.

- All 18 archived development forests matched CNS on 36 ordered bases
  and 1,929 directed joints. Across the same fixed partitions, 23 of 36
  physical bases changed from `f62d2a50` and six forests changed component
  order. Group membership, undirected joint sets, cuts and degrees of
  freedom stayed identical. The explicit negative control reproduced
  every field of the previous trees.
- Rebuilding the original, swapped and isolated graphs from the
  [CPU reference results](#cpu-reference-results) table reproduced all
  30 recorded base choices in order. Six of those 18 checks repeat
  original archive cases. No new CNS process or GPU job was needed.

### For human review

Review how the initial candidate in one component can change a winner
in another, and how base order maps to velocity slots. The two-member
fallback has synthetic coverage only. The builder rejects isolated
singletons, components with no suitable base and cycles remaining after
the designated cuts. These checks use fixed partitions and cannot establish
trajectory or score equivalence.

### Integration of reference atoms and weights

In `5ca27eed`, `gpu/tad.py::reassign_plan` applies the rule pinned in
`1efcde77`. The directed tree identifies eligible children. The last
singleton child in MTF bond order wins, falling back to the last child
when none is a singleton. Each shared endpoint carries weight 0.5 in
both fits, including when a singleton lends its own atom and borrows
another. All other weights are 1. Missing, repeated or inconsistent
joint records stop plan construction.

The offline probes compare the native point lists and weights with the
unchanged diagnostic plan, check total weight 1 per atom and use the
native plan for comparison with CNS coefficients. The checks in the
[group numbering section](#integration-of-cns-group-numbering) passed
with 53 tests, including 82 synthetic graphs. An independent triangle
test recovered the selected and unselected weights from projected motion
for both child orders and all four endpoint orientations.

- Across 18 archived development topologies, all 1,929 directed joints
  matched both CNS coefficients. There were 1,028 shared endpoints across
  those comparisons. The reference choice changed for 17 group instances
  relative to `9aa60be9`. The explicit legacy control reproduced that
  revision's complete point and weight lists on all 18 topologies.
- The archived 127-atom replay with CNS root 55 gave maximum absolute
  velocity differences of 9.87521e-12 on R1 and 8.61866e-13 over the
  381 unit inputs. With the new weights and the deliberately wrong root
  3, the differences were 126.976 and 6.0806. The earlier table records
  the original weights. Reproduce this offline check with
  `python3 -IB scripts/cnstad/audit_reassignment.py` from this directory.

### For human review

Review the child priority, record order and sharing in `reassign_plan`.
The `probe_velocities.py` CLI preserves the historical negative control.
`probe_references.py` checks the integrated rule. This integration reused
archived evidence and synthetic inputs. No new CNS or GPU runs were made.
At that checkpoint the stage drivers still drew generalized velocities.
The subsequent integration is described below. CPU/CNS remains
the default and the historical Gate 3 failure and block stand.

## Cartesian velocity stream

`gpu/velocity.py` follows the local `3105ef38` Linux binary for the
campaign's ambiguous-only inputs. Each model has its own stream. The CPU
scripts set the seed immediately before `read_data.cns`. A random NOE
partition consumes one uniform per restraint per pass. Empty partitions
can cause up to ten additional passes. The equal-count case takes one
pass. If there are too few restraints the subsequent `part=1` also
consumes a pass. With random removal off, CNS skips the initial
partition but still makes that fallback pass for too few records.
The implemented velocity stream misses this case. See the
[partition investigation](PARTITION_REFERENCE.md).
These offsets affect the velocity stream only. The existing working-set
selection in `GPUTerms.active` is unchanged. Its single-pass implementation
has no retry logic. See the separate finding below.

The numerical reconstruction uses the binary's `ggubfs` multiplier,
modulus and rounded scale. `gauss` sums twelve consecutive uniforms in
order and subtracts six. `xrmaxw` scales by
`sqrt(0.001987191 * temperature / mass) * 20.45482949774598` in Å/ps.
Use double precision on the host. The three component passes consume
36 uniforms per atom. Additional draws were measured by reading the
next `random()` on inert, synthetic chains. Each singleton group costs
three uniforms on topology creation and three more on reassignment.
A carried cycle and a topology reset alone consumed none.

The fixed values in `t_velocity_stream_offline.py` come from a serial
eight-point chain with group sizes 3, 1, 1, 3. The setup was
`probe_bases.topology_commands` with seed 12345 set just before the
first topology and five synthetic assignments (point i to i+2) split
into two partitions. All masses were 100. The four draw temperatures
were 2000, 1500, 1000 and 500 K. The second stage reused the first
topology. Each later stage reset and rebuilt it. Each draw was followed
by two force-free one-step calls at timestep 1e-7, first with
reassignment and then without. The test checks vx of point 1, vy of
point 4, vz of point 8 and the next uniform after 1,199 draws.

The archived 127-point R1 input has 32 singletons. Starting from its
seed 12345 with no partition, the 381 components agree with the
12-decimal CNS input dump to a maximum absolute error of 4.994e-13.
The maximum error against its one-step output was 3.280e-12 Å/ps.
`audit_reassignment.py` repeats both comparisons. This isolates the
draws and projection. Full trajectories, other random consumers and
GPU execution remain unverified.

## Stage driver integration

The opt-in single and batched flexref paths now use `md.stage_state`.
It constructs fresh frames at the current coordinates and calls
`tad.reassign_plan` with the original bond order. Each model draws its
own Cartesian velocities, then `tad.cns_reassign` fits the base motions
and projects real joints in tree order. Host float64 arithmetic keeps
the verified scalar fit in both drivers. Batched joint rates start after
all padded base slots. Unused rates stay zero. Only the initialized state
enters the integrator. The extra host transfers and fitting cost remain
unmeasured on GPU.

Each enabled stage draws once at its initial bath. A zero raw step count
skips the whole stage. A positive count that truncates to zero per cycle
still initializes the stage and produces no temperature samples. With
all MD disabled the final minimization retains the initial scales. Hot
and cool1 share a topology when both run. Later stages rebuild it.
Subsequent cycles carry the state. No fitted scale or generalized Maxwell
fallback was introduced. The former chunk seed and diagnostic `seed_rng`
overrides were removed. The single-model diagnostic now labels its
output with the model's CNS seed.

### CPU verification

From this directory, with CUDA hidden and BLAS and OpenMP set to one
thread, the following offline checks passed.

```sh
cd scripts/cnstad
python3 -IB -m unittest discover -s . -p 't_*_offline.py'
python3 -IB probe_numbering.py
python3 -IB probe_references.py
python3 -IB probe_bases.py
python3 -IB audit_reassignment.py
```

- 68 synthetic tests passed, including 15 velocity stream and driver
  tests. The checks exercise all 16 enabled-stage combinations, missing
  joints, non-finite inputs, degenerate axes, mixed forests, all three
  batch layouts, reordering and separate chunks. The coupled zero-force
  scalar and batched drivers agreed on final coordinates within 1e-11 Å
  over 41 cycles. A CPU stand-in exercised the capture and replay control
  flow. Actual CUDA graphs remain untested.
- The eight-point synthetic chain above also served as an independent
  CPU/CNS check. With seed 7243 for the three coordinate passes and
  seed 12345 for dynamics, the one-step check used no partition and
  timestep 1e-7. The four-stage check used five synthetic restraints,
  one step per cycle, 1, 10, 10 and 20 cycles and timesteps 8e-7, 8e-7,
  1e-7 and 1e-7. Both controls disabled forces and temperature coupling.
  Across all 24 velocity components the maximum absolute errors after
  the four stages were 2.95e-13, 1.37e-13, 9.42e-14 and 6.51e-14 Å/ps.
  The regression keeps three components per stage and all 24 for the
  separate single step. Test tolerances apply only to these synthetic
  arithmetic checks.
- The archived checks still matched 18 graphs, 1,965 groups, 36 bases
  and 1,929 directed joints and their coefficients. R1 and the 381
  unit-input errors remained unchanged.

### Separate restraint partition finding

With seed 3, three synthetic restraints and two partitions, CNS reported
counts (3, 0), retried and reported (1, 2). With test set 2 it held out
two restraints. The existing `GPUTerms.active` uses only the first draw
per restraint and keeps all three. The velocity stream advances by all
six draws in this example. Changing which restraints act on the system
needs separate human review. The [CPU investigation](PARTITION_REFERENCE.md)
found no mask or stream differences for 800 development seed/count inputs
and confirmed several differences on synthetic controls. This evidence
does not explain the historical Gate 3 failure.

### For human review of activation

Review the stream offsets, topology reuse, current-coordinate projection,
padding and restraint finding before any validation. CPU/CNS remains the
default. This change leaves the campaign paused, the recorded failure
and block intact and the validation panels and budgets untouched.
