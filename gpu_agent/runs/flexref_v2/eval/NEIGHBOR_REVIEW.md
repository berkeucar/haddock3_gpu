# Flexref v2 development review of neighbor lists

## Try 3 confirmed a missing in-cutoff pair

At step 4 of the final cooling stage, one PeNi4 model was missing both
directions of one pair inside the cutoff at the k4 force evaluation. Its largest
atomic displacement from the last list build was 1.381812 Å. This
establishes a coverage error in this run. We cannot infer which
interactions were present in earlier runs or explain the historical
score discrepancy from this observation.

| Development pair | Completed | Periodic checks over 1 Å | Model and force evaluations over 1 Å | Largest displacement | Missing entries | Extra entries |
|---|---:|---:|---:|---:|---:|---:|
| PeNi4 vs ompC | 64/64 | 4 | 399 | 2.038571 Å | 2 | 0 |
| LoGi1 vs sltY | 64/64 | 3 | 446 | 2.191577 Å | 0 | 0 |

The [probe](scripts/neighbor_probe.py) recorded k1, k2 and k4 for
12,000 integration steps on each batch. k3 uses k2's position. For
every model and force position over the 1 Å limit, the probe compared
the active entries with a fresh FP64 search at that position. It also
checked three first-step controls per stage per pair. Together these
gave 869 comparisons. The existing symmetric CUDA list stores each
interaction twice. Comparing entries includes the topology flags.

The largest absolute difference between recomputed force components
on the affected row was 0.001953125. Other comparisons with identical
active entries showed differences up to 0.75 and 1.25 respectively.
Rebuilding can change FP32 reduction order. These differences cannot
isolate the force from the lost interaction. The probe never supplied
its recomputed forces to the integrator.

Slurm job `9986711` completed in 18 min 53 s, exit `0:0`. The
[command](../try_003_20261221-231600/cmd.sh) pins the diagnostic and
runner from `eed4a2d7`. Both batches used the same 64 starts and seeds
as try 2, both minimizations and all four dynamics stages. Each had
41 graph captures. The measured module windows were 374.209 s and
847.524 s with median GPU use of 97% and 99% and sampled peaks of
4,594 and 7,860 MiB. The optional upstream analyses had the same
subset-related warnings as try 2.

The raw development data stay in the live run directory. SHA-256
digests identify the records.

| Record | Digest |
|---|---|
| Try 3 `dynamics.json` | `47e88a1bdc755cf94d4236f1885d7a608b69e8670d53b00eed53695f87287a70` |
| PeNi4 `run/log` | `3b00420d1da0007ed8cb74a72a84070bdf75a90933f3473ffa0e4a9131b00285` |
| LoGi1 `run/log` | `3517c722503494c0a7a10626b49582df20d6cb2316f1951708c7ef6703e38e4f` |

## Correction and CPU reference

At `3105ef38`, the all-atom settings in
[read_param.cns](../../../../src/haddock/modules/refinement/flexref/cns/read_param.cns)
specify a 9.5 Å list, an 8.5 Å interaction cutoff and a 0.5 Å tolerance.
The exact internal CNS rebuild schedule is unknown. The batch GPU
implementation retains its existing 10.5 Å candidate radius and the
physical cutoff. If each atom moves at most 0.5 Å from its list build,
an interacting pair could have been at most 9.5 Å apart at that build.
This leaves 1 Å of additional search margin. The search uses centered
FP64 coordinates and direct differences at extreme coordinate spreads.
The force precision, exclusions, scaling, seeds and temperature schedule
are unchanged. List rebuilds can change floating-point reduction order
and subsequent trajectories.

The [batch driver](../../../../src/haddock/modules/refinement/flexref/gpu/batch_md.py)
measures the three force positions inside each CUDA graph replay against
the active list's build coordinates. A replay changes only a trial copy
of positions and velocities. If any displacement exceeds 0.5 Å, the
driver discards the proposal and recomputes the step from the original
state, rebuilding before each force that needs it. This consumes no
additional velocity draws or integration steps. The scalar GPU module
driver and eager fallback also check each position. The CPU/CNS default,
energy minimizations and emref path are unchanged.

`list_violations` retains the old periodic boundary diagnostic.
`over_skin_trials` counts discarded proposals exceeding 1 Å. Only
`max_accepted_disp` refers to force positions used in completed dynamics
steps. `force_evals` counts accepted TAD evaluations and minimization
evaluations, excluding graph warm-ups and discarded proposals.

The 107 CPU-only offline tests passed. Synthetic cases cover a transient
lost interaction, a harmless translation, the tolerance boundary,
extreme coordinate offsets, missing and nonfinite samples, graph buffer
growth and reuse, and recovery of positions and velocities through
rejection and subsequent acceptance. A separate Codex reviewer checked
the code. Human scientific review is still required.

## Try 4 exercised the correction on both GPUs

[Job 9986771](../try_004_20261222-002128/cmd.sh) completed in 15 min
19 s, exit `0:0`. It ran the code at `3466b1cc` without the try 3
probe. Both 64-model batches used the same starts and seeds as try 2.
All 128 outputs passed the runner's completeness and identity checks.
The upstream analysis warnings persisted outside the flexref module.

| Development pair | Accepted TAD force evaluations | Max accepted displacement | Recomputed steps | Rejected proposals over 1 Å | Max proposed displacement |
|---|---:|---:|---:|---:|---:|
| PeNi4 vs ompC | 36,000 | 0.49999916 Å | 913 | 2 | 1.444873 Å |
| LoGi1 vs sltY | 36,000 | 0.49999376 Å | 949 | 2 | 1.269175 Å |

Each batch completed 12,000 integration steps, with 41 graph captures
and 400 additional minimization evaluations. Neither batch had a
periodic boundary violation. All accepted force positions satisfied
the 0.5 Å bound. This checks the geometric safeguard. Try 4 did not
independently enumerate every possible pair at every force evaluation.

| Development pair | Module time | Median GPU use | Sampled peak |
|---|---:|---:|---:|
| PeNi4 vs ompC | 333.218 s | 97% | 4,684 MiB |
| LoGi1 vs sltY | 867.899 s | 99% | 7,178 MiB |

Module windows use each assigned RTX A6000's 1 Hz measurements.
These development measurements cannot establish Gate 2 performance
or Gate 3 equivalence.

| Record | SHA-256 |
|---|---|
| Try 4 `dynamics.json` | `eeb46065b9325ef4682cb32cf057347219e61b12a6a7c7c19e2032a5124e5e04` |
| PeNi4 `run/log` | `f32cd31772ac9a29d7f77fe68ee1674fde3dcb237eaaa90f84a1ca7330ecc1d7` |
| LoGi1 `run/log` | `9d50f1e0de0bad22158944278a74d1b52de62159d52e757bcb21b7a1899f0f53` |

## Try 5 passed formal Gate 1

Slurm job `9986809` completed in 5 min 35 s, exit `0:0`. The frozen
worker produced a fresh development table on the same source tree as
try 4, `6cb2f199e046f86b652839c7090b87bbcf547f0f`. The frozen evaluator
[passed all ten terms](try_005/parity.md) on 240 models from the two
development pairs. All 2,400 comparisons were within their respective
tolerances. The minimum Pearson correlation across terms was
0.9999999987. The receipt, table and report hashes match the ledger.
Gate 1 checks the terms at fixed inputs. Trajectory equivalence remains
unestablished.

## For human review

Review the AI-written correction at `3466b1cc`, especially the
accepted-step checks, restoration of positions and velocities, and
the candidate search precision. Review the evidence above for the
remaining differences from CPU/CNS. This cycle used three of the four
authorized development allocations. No held-out validation was run.
The original flexref Gate 3 failure and blocked status stand. The
operator retains scientific acceptance and the decision on validation.
