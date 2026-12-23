# Phase A · CPU/CNS solver diagnostics

AI-written evidence for human review, 2026-12-23. The candidate remains
`0374885c`. No scientific solver or protocol was changed. These are
development observations, with no gate or acceptance decision.

## What CNS did

The reference binary at `3105ef38` (SHA-256
`ce6b0c6b9d38e09991fb15431402e92cb38c723544b2dcca7a8dc28b66643927`)
kept all four groups, three directed joints and nine reported degrees
of freedom on the numbered eight-point control. Two hinge columns of
the independently constructed Cartesian velocity map coincide for a
straight chain. Its rank is eight. A rigid translation along all three
coordinates cannot separate these motions.

CNS sometimes aborted with `%SWEEPOUT2 ... THERE IS A ZERO DETERMINANT`
and **returned process status 0**. The diagnostic checks the transcript,
step, topology, reference coefficients and vector outputs. It records a
known abort only for the deliberate singular control. An abort supplies
no final velocities. A finished step alone cannot establish independence
of the coordinates.

| Translation per axis (Å) | CNS at dt 0 | CNS at dt 1e-7 | Batched FP64 CPU first failure at dt 1e-7 |
|---:|---|---|---|
| 0 | Finished | Finished | k2, pivot 8 |
| 1 | Zero determinant | Finished | k4, pivot 8 |
| 10 | Finished | Finished | k4, pivot 8 |
| 50 | Zero determinant | Zero determinant | k1, pivot 8 |

All four failures had finite inputs, right-hand sides, kinetic energies
and temperatures at the flagged site. The pivot index is one-based.
The CNS zero-step command still executes dynamics. The candidate
zero-step comparison isolates reassignment only. The earlier
[synthetic probe](validation_002/INVESTIGATION.md) used its own velocity
stream, temperature coupling and schedule. Here the candidate receives
CNS's measured Cartesian draws directly, with coupling disabled.

With bends of 0.001 and 0.25 Å, the velocity map had rank nine at all
four translations. All 16 comparisons (two timesteps per geometry)
passed the existing diagnostic tolerances. The most ill-conditioned of
these active mass matrices had a spectral condition number of about
3.81 × 10¹¹. A large condition number alone cannot justify deleting a
motion. The singular controls establish neither a general CNS fallback
nor the cause of the three held-out failures.

## Cooling boundary

The unchanged [CNS driver](../../../../src/haddock/modules/refinement/flexref/cns/flexref.cns#L424)
resets torsion topology before cool2 and cool3, switches from side-chain
to backbone flexibility and uses a timestep factor of one in both.
Both cooling scripts draw Cartesian velocities and request reassignment
on the first cycle. The [batched driver](../../../../src/haddock/modules/refinement/flexref/gpu/batch_md.py#L182)
builds fresh trees at current coordinates and initializes the stage
before graph capture. The synthetic transition test changes the tree
between stages and checks the boundary position and one redraw per stage.

| Development example | Stage | Groups | Joints | Active matrix rank / DOF | Condition number |
|---|---|---:|---:|---:|---:|
| PeNi4 model 1 | cool2 | 83 | 81 | 93 / 93 | 4.54 × 10⁷ |
| PeNi4 model 1 | cool3 | 115 | 113 | 125 / 125 | 2.93 × 10⁸ |
| LoGi1 model 13 | cool2 | 197 | 195 | 207 / 207 | 2.67 × 10⁷ |
| LoGi1 model 13 | cool3 | 267 | 265 | 277 / 277 | 2.25 × 10⁸ |

For these archived topologies, the predicted roots, joint endpoints,
reference points and weights matched the CNS replay. All eight comparisons
passed. Maximum absolute velocity and coordinate errors were below
6.12 × 10⁻¹² and 2.07 × 10⁻¹², respectively. Relative kinetic energy and
temperature errors were below 4.82 × 10⁻¹⁴. The existing diagnostic
limits are 1e-8, 1e-10, 1e-9 and 1e-9 in that order.

Each replay uses the same pinned starting geometry for both topologies,
numbered graphs, uniform mass 100, zero applied forces, no thermostat
and one CNS step at dt 0 or 1e-7. The controls isolate reassignment and
first-step inertia. They cannot establish the topology, velocities or
forces reached during a full cooling trajectory. No failed validation
input was replayed. No evidence here singles out reassignment as the cause.

## Reproduction and interpretation

The [observer](scripts/solver_trace.py) is an opt-in Python line tracer
outside the candidate. It takes per-row tensor snapshots around the
original solve. It observes the raw Cholesky status before masking,
unmasked RHS, solution before coupling, kinetic energy, temperature,
final acceleration and sticky solver flag. k3 shares k2's factor only.
Use the FP64 spectrum helper on a separate CPU snapshot excluding padding.
Factor diagonals are diagnostic bounds on the observed diagonal entries,
not singular values. Ignore diagonal magnitudes on failed factorizations.

For a single step, call `begin(stage, cycle, step, phase)`, enter
`observe()`, then call `report(accepted=...)` outside the context using
the caller's actual decision. Preserve any solver exception. The first
anomaly per row is retained. Four observed sites mean a complete trace
even when k4 failed. A rejected or over-skin proposal is never an accepted
step. Use separate contexts for each warmup, single-step graph capture
and checked recomputation. For future GPU testing, retain the observer
and its device buffers, reset before each replay on the execution stream
and read after replay and the existing checks. Never wrap a multi-step
constructor in a single trace. No production instrumentation, CUDA
replay or GPU overhead measurement was authorized or tested.

From the repository root, offline synthetic checks use

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
scripts=gpu_agent/runs/flexref_v2/eval/scripts
python3 -IB -m unittest discover -s "$scripts" -p 't_*_offline.py'
```

The separate, explicitly authorized CPU probe used
`nice -n 19 python3 -IB "$scripts/probe_solver_cns.py" --cns`
with PyTorch 2.6.0 on CPU. It requires the approved checkout, no open jobs,
the pinned binary and private development inputs. It produces aggregate
observations only. The 32 cases include three intentional singular-control
CNS aborts. Diagnostic outcomes can depend on floating-point implementation.

## For human review

The [earlier validation failure](validation_002/REPORT.md) stands. A generic
mass-solve exception cannot identify a specific failed operation. Keep
the last validation slot paused. The evidence does not support adding
damping, changing the motion basis, skipping rows, retrying automatically
or overriding failures. Any solver proposal requires separate scientific
review and authorization against the reference procedure.
