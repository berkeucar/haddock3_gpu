# Investigation of flexref v2 validation 2

[Job 9987046](REPORT.md) failed during execution. The investigation
uses the recorded failures to locate the checks and synthetic fixtures
to test them. It does not run the held-out panel, calculate partial
verdicts or modify the candidate at `0374885c`.

## Permission failure on the local selection file

At approximately 13:44:04 MST on 2026-12-23, the preparation process on
dlhost13 received `EACCES` opening the **second write** to the attempt's
`run/02_seletop/io.json`. The traceback reaches
[prep_arm.py line 196](../../../stage0_baseline/eval/scripts/prep_arm.py#L196)
and the open in `Path.write_text`. There was no GPU invocation for this pair.

The frozen preparer copies the original file with `copy2`, then
[rewrites it](../../../stage0_baseline/eval/scripts/prep_arm.py#L179)
with paths pointing into the new run. It reads this copy back, converts
each distinct model's seed to an integer and adds the requested offset.
The second write happens even for offset zero. The first write and
read therefore succeeded. The second open failed before the seed table
and configuration were written. The original reference was never
the destination.

Read-only inspection from hpce705 found the following.

- All ten attempted pairs' original selection files had mode 0644 and
  the current user's UID. All ten local selection files had mode 0644,
  the same UID and write access for the inspecting user. The failed
  copy is a regular file with one link. Its containing directory permits
  the owner to write. The reported POSIX ACLs for both contain only
  owner, group and other entries.
- The failed copy is 23,236,235 bytes. Its last modification was
  13:44:00.576 MST. Its SHA-256 is
  `8399f6df9a52794ffb0e1caac82f8ca3729cbe4468db1afb0ed9bb7b299c9164`.
- The inspection host sees an NFSv3 mount. Present-day access from this
  host cannot establish which identity, access checks or filesystem
  conditions applied to the worker at the instant of failure.

### Isolated reproduction

Run `gpu_agent/env/bin/python -IB gpu_agent/runs/flexref_v2/eval/scripts/t_preparation_offline.py -v`
at the repository root. The [four tests](../scripts/t_preparation_offline.py)
exercise the frozen preparer with private synthetic inputs and output
paths under a temporary directory. All four passed on hpce705.

| Condition | Observation |
|---|---|
| Writable input and offset zero | Write, read, write. The seed, shared reference and rewritten path survive. |
| Synthetic source mode 0444 | The copied mode prevents the **first** rewrite. |
| Injected denial on the first open for writing | The copy retains the original paths. |
| Injected denial on the second open for writing | The repointed file remains, the seed table and config are absent, and the existing run cannot be reused. |

The second injected denial reproduces the failure location and artifact
pattern. The ordinary read-only source explanation conflicts with both
the first successful write and the observed modes. The source of the
actual denial remains unresolved.

### Next evidence to obtain

A storage administrator could check the worker and server access records
for dlhost13 at that timestamp. No external contact was made. For an
approved infrastructure change, record the effective UID and GID,
operation, errno and file and directory metadata at failure. Consider
preparing the final selection metadata in memory and publishing once
into a fresh directory. Verify serialization, shared references, paths
and seeds for every arm first. The preparer is frozen. Changing it
requires operator authorization and a renewed manifest. Do not change
reference permissions or resume in a partial directory.

## Numerical failure during final cooling

**A successful Cholesky factorization can miss a redundant joint.**
The synthetic example below reproduced that weakness on CPU. The
held-out logs cannot establish whether this was the failure mechanism
in validation 2.

### What the three traces establish

All three runs completed cool2 in the affected batch. Cool3 selects
the backbone flexibility settings, rebuilds the tree and reassigns
velocities. The reported exceptions occurred 23.2, 21.9 and 53.0 s
after the preceding cool2 log messages on devices 3, 2 and 1. This
interval includes setup and graph work. It does not identify the step.

All traces reached [batch_md.py line 298](../../../../../src/haddock/modules/refinement/flexref/gpu/batch_md.py#L298)
after CUDA graph replay. The driver checked the failure flag before it
read the displacement and before it copied a proposal to the live state.
The failed proposal's displacement is unknown. There is no logged
evidence linking the errors to a neighbor-list miss. Startup, including
the initial velocity checks, had progressed far enough to run a graph.

The [batched solver](../../../../../src/haddock/modules/refinement/flexref/gpu/batch_tad.py#L269)
retains a per-row flag across intermediate evaluations. A nonzero
Cholesky status, nonfinite factor, nonfinite acceleration or nonfinite
kinetic energy can trigger the same message. At k3 the integrator
reuses the k2 positions and factor but recomputes the acceleration.
The message cannot identify the first failing quantity, pivot or
substep. Retrying the same candidate would still lack that information.

### Independent geometry check

The [synthetic probe](../scripts/t_solver_offline.py) starts from eight
points in four rigid groups. It constructs the Cartesian velocity map
`J` directly from rotations about axes and translations. The mass
matrix is `Jᵀ diag(m) J`, with mass 100 per point and coordinate.
The probe compares this construction to the actual implementation
without padded degrees of freedom. The straight fixture has two
consecutive joints on the same line. Rotating them equally in opposite
directions moves no point. Two columns of `J` are identical, giving
rank 8 for nine degrees of freedom at every translation.

The following observations use the default tree algorithm, FP64 on
CPU, and a zero-force synthetic RKN4 step of 10⁻⁷ ps. Each translation
adds the listed value to **each** coordinate. The joint redundancy
and exact rank are invariant under this change of origin.

| Shift per axis | Initial factorization | First observed rejection |
|---|---|---|
| 0 Å | Fails at pivot 8 | Step 1, k1 |
| 1 Å | Reports success | Step 1, k2 |
| 10 Å | Reports success | Step 2, k2 |
| 50 Å | Fails at pivot 8 | Step 1, k1 |

At shifts 1 and 10 the computed mass matrix itself had two identical
columns. The corresponding diagonal entry of the Cholesky factor was
approximately 4.46 × 10⁻⁷ and 3.37 × 10⁻⁸ respectively. Rounding can
leave a small positive value where the exact pivot is zero. At shift
10 a complete step succeeded before the failure. Peak movement through
that failure was below 0.000003 Å. This reproduction requires neither
a stale neighbor list nor a GPU.

A second fixture displaced one hinge endpoint by 10⁻⁶ Å. Its Cartesian
map had rank 9. The initial factorization succeeded at shifts 0, 1 and
10 and failed at 50. The well-separated control (0.25 Å offset) ran
two steps at every shift with all three batched algorithms. The tests
also produced the same error message with a zero-inertia terminal joint,
an injected nonfinite force on a full-rank system, and zero kinetic
energy with temperature coupling enabled. The last two cases had
successful factorizations. None of these synthetic conditions was
observed directly in a failed held-out state.

### Reproduction

From the repository root, with GPU visibility disabled and one CPU thread
per library, run the following offline commands.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
scripts=gpu_agent/runs/flexref_v2/eval/scripts
gpu_agent/env/bin/python -IB -m unittest discover -s "$scripts" -p 't_*_offline.py' -v
gpu_agent/env/bin/python -IB "$scripts/t_solver_offline.py" --probe
```

All nine tests passed in both local CPU environments. PyTorch 2.12.0
with NumPy 1.26.4 and PyTorch 2.6.0 with NumPy 2.2.6 produced the same
tree outcomes above. The tests check geometry, positive controls and
failure propagation. The probe reports the rounding-dependent outcomes
separately so future implementations need not reproduce a false success.
No CUDA replay or reference CNS run was performed in this investigation.

## For human review

The CPU/CNS reference remains `3105ef38`. This investigation tests
an AI-written implementation against a kinematic identity. It does
not establish how CNS handles redundant coordinates. Gate 1 checks
fixed-coordinate scoring and cannot establish dynamics stability.

I recommend keeping the final validation slot unused. For a separately
approved investigation on synthetic and development systems, capture
the first failing cycle, step, substep, row, Cholesky status and finite
checks for the inputs, right-hand side, raw solution, kinetic energy
and temperature coupling. Distinguish a rejected graph proposal from
an accepted step. Compare suspect motion directions in Cartesian space
with the CPU/CNS procedure before proposing a numerical change.
Do not infer a repair from the held-out failures, discard rows,
regularize the matrix or change the reference protocol on this evidence.

Validation 3 remains paused. Under the existing safeguards a retry
requires the same source and explicit operator approval. A corrected
source would require a separately authorized revision and fresh evidence.
