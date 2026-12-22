# Phase 1B-F independent scientific review

**Recommendation at `e2eb23b5` — keep GPU development and validation paused.**
A synthetic minimization gives a different answer when another row is
added to its batch. The mass matrix solve can fail without producing
non-finite coordinates. The evidence checks also permit a Gate 1 pass
without a corresponding calculation. Address these issues before spending
a development try or relying on the gates.

A separate Codex reviewer inspected the scientific diff from `1d60d334`
through `adc5aa5c`, the recorded CPU checks and the relevant validation
changes through `e2eb23b5`. The primary Codex session checked the sources
and ran the CPU reproductions below. Both reviews are AI work. Scientific
inspection and acceptance remain with the operator. This review changes
no gate, verdict, decision, approval or budget.

## Evidence for the velocity change

- Git comparison against `3105ef38` found the same flexref and emref CNS
  recipes and Linux x86-64 CNS binary. Both modules still default to CPU.
- For the cases covered by the [velocity investigation](VELOCITY_REFERENCE.md),
  the group merge order, forest-wide base selection and shared reference
  weights in `tad_topology.py` and `tad.py` agree by inspection with the
  reconstructed rules. The earlier work reported 1,929 directed joints
  across 18 archived topologies. Its 22 full-system observations used
  fixed partitions, force-free projection or a tiny step. The largest
  reported velocity error was 9.02e-12 Å/ps.
- `velocity.py`, `md.py` and `batch_md.py` now carry a separate stream
  for each model after partition selection. Enabled stages draw Cartesian
  components at the initial bath and project them at current coordinates.
  Hot and the first cooling stage reuse topology when both run. Existing
  synthetic tests cover all 16 stage combinations, padded rates, ordering,
  scalar and batched execution, and comparison with recorded CNS values.
- The [partition investigation](PARTITION_REFERENCE.md) reported agreement
  on 800 flexref development seeds with dummy records of the specified
  counts. It checked masks and the next draw. The emref driver and both
  scoring paths now share the selection rule. Actual parsing, full forced
  trajectories, difficult loop topologies, emref-specific parity, real
  CUDA graph replay and GPU performance remain open.

The earlier Gate 3 score differences of −10.06 and −10.66 remain unexplained.
No evidence here attributes them to a particular defect or establishes
improvement. Original flexref stays blocked and its first validation remains
charged. The 12 development tries for `flexref_v2` have not started.

## Numerical findings before GPU development

Paths below are relative to `src/haddock/modules/refinement/flexref/gpu/`
unless otherwise stated. Line references use `e2eb23b5`.

### 1. Mixed batches can discard a minimizer step

**Reproduced in the real batched driver and solver.** In
`batch_md.py:96–146`, padding uses index zero. Multiplying a displacement
by zero still writes the old coordinate to the indexed destination. If
atom zero is free in a shorter row, the real and padded slots write to
the same location. Both the trial and final coordinate writes are affected.
This predates the velocity change and operates before and after dynamics.

The diagnostic substitutes a quadratic objective, ½(x₀ − 1)², starting
at zero. The shorter row has free index 0 and the longer row has free
indices 0 and 1. All dynamics are disabled. Both minimizations use ten
evaluations at most.

| Free counts in batch | Returned x₀ in row order | Final energy | Solver status |
|---|---|---|---|
| 1 | 1 | 0 | 0 |
| 1, 1 | 1, 1 | 0, 0 | 0, 0 |
| 1, 2 | 0, 1 | 0.5, 0 | 131, 0 |
| 2, 1 | 1, 0 | 0, 0.5 | 0, 131 |

Status 131 means the evaluation limit was reached
(`sampling/rigidbody/gpu/zxcgr_batch.py:121–122`). The evidence of error
is the changed result for the identical input. The status alone does
not establish a failed scientific run. No campaign occurrence was inferred.

**Required check.** Ensure padded slots never write to a physical index.
Compare trial coordinates, returned coordinates and objective values with
single-row runs for both orderings, varied masks and chunk boundaries.

### 2. A failed factorization can return finite coordinates

**Reproduced with a degenerate synthetic group.** The batched acceleration
path discards the status from `cholesky_ex` and uses its factor
(`batch_tad.py:255–266`). The former velocity sampler also performed a
checked factorization at startup. The new projection no longer calls that
sampler. The end-of-stage check in `batch_md.py:261–265` only tests positions.

With four collinear points in one of two rigid groups, the three solves
in a force-free step reported factorization codes 12, 12 and 0 on the
review host. All final coordinates were finite. The exact pivot can vary
by numerical backend. An isolated two-point base also lacks one observable
rotation. A successful geometric fit cannot certify the mass matrix.

**Required check.** Reject unsupported degeneracies and propagate any
solver failure by model, including intermediate evaluations and graph
replays. Exercise healthy, singular and mixed batches. Never silently
regularize the matrix or consume an invalid solution.

### 3. The cooling-cycle energy stop is missing

**Source comparison and synthetic control.** CNS evaluates energy at the
end of each cooling cycle and stops above 99,999,999
(`sa_ltad_cool1.cns:122–126`, `cool2:123–127`, `cool3:121–125`).
The batched driver requests forces only. The scalar driver also omits the
stop. A stub returning constant energy 100,000,000 and zero forces ran
through all ten first-cooling cycles. This checks control flow only.

**Required check.** Compare the same CNS energy at the cycle endpoint.
`tad.py:341–380` returns information from the start of the step. A
force-only subset or the initial energy would give a different test.
Cover the threshold, a value just above it and non-finite values.

### 4. Unsupported inputs and retained stage settings

| Observation | Impact and follow-up |
|---|---|
| A parsed assignment with one unmatched endpoint becomes a record in `sampling/rigidbody/gpu/cnsio.py:288–308`. The guard in `parity.py:165–174` checks only an empty list. | The CPU tensor probe gave infinity for the active record and NaN for the masked one. Distinguish this input from a genuinely empty table. Refuse it before partitioning pending an independent CNS comparison. This is shared with emref. |
| With only hot and cool1 enabled, the last scheduled interaction scale was 0.001. The helper `final_em_scales` in `md.py:198–204` returned 1.0 for final minimization. | `sa_ltad_cool1.cns:109–113` applies the scale before incrementing. `flexref.cns:451–460` minimizes before resetting interactions. Verify the retained scale for each allowed schedule. The full default schedule ends at 1.0. |
| The hot stage floors an explicit zero to 1e-6 in `schedule.py`. | The hot CNS script uses the value directly. The cooling script introduces the floor later. Check zero separately from small positive inputs. |
| `parity.py:114–118,243–245` inserts and scores cool3 switches on both sides. | The actual cool3 script uses cool2 switches. Final scoring resets class scales only (`flexref.cns:549–556`). Equal defaults conceal this. With all MD disabled, the switches and asymptotes from `read_data.cns:51–64` persist. Verify against independently derived settings or exclude unsupported options. |
| A two-base system with no joints projects, then raises `IndexError` on the scalar first step. The batched step returned finite coordinates. | Empty index lists become floating-point tensors in `tad.py:110–113,267`. Extend coverage through integration in both paths. |
| `velocity.py` checks the upper signed seed bound only. | Values below the signed 32-bit range silently enter the nonpositive-seed branch. Define and test the valid input domain. No effect was shown for the documented development seeds. |

## Evidence checks before any gate is trusted

Paths in this section are relative to `gpu_agent/`. These findings concern
future evidence. The synthetic examples used no held-out results.

1. **A completed try can acquire its parity table afterward.**
   `analysis/flexref_revision.py:31–73` compares the source tree, job,
   directory and file age. It first hashes the table during evaluation.
   In a temporary repository, the job ran only `true` and was finalized
   without a table. Writing an exact synthetic table afterward yielded
   a Gate 1 PASS and the simulated ledger allowed validation slot 2.
   Require the approved parity calculation to record its inputs, device,
   source and output hashes inside the allocation, with a completion record
   verified before marking success. Reject a substituted table, a job that
   never ran parity, and missing or stale computation evidence.
2. **Gate 1 can pass large surface errors or undefined correlation.**
   `STATS_PLAN.md` §6 specifies a buried surface area (BSA) tolerance of
   5 Å². `analysis/evaluate.py:289–292` takes the larger of 5 and 1% of
   the reference. On 200 synthetic models with references 1,001–1,100 Å²,
   an error of +6 Å² on every model passed with 100% reported in tolerance.
   Separately, a constant reference score of 2 and predictions alternating
   between 2 and 2.1 received Pearson r = 1. Correlation is undefined
   for constant inputs. Confirm the BSA rule with the operator, require
   defined correlation or an explicitly reviewed exception, and add tests
   for exact boundaries, both constant-input cases and non-finite results.
   Do not reinterpret historical passes.
3. **The pairing key can disagree with metadata.**
   `analysis/validation_attempt.py:82–122` checks output names, origins and
   flexref seeds. `analysis/collect_metrics.py:57–79,122–128` obtains the
   actual pairing key from the model's initial-structure remark. Swapping
   two labels among 400 dummy files passed the worker check. The reader
   returned 400 unique keys with two wrong associations. This isolates
   the handoff between those functions. It does not simulate a full
   structural evaluation. Also, repeated remarks and duplicate coordinate
   keys can overwrite earlier values. Require unambiguous per-file identity
   and agreement with prepared inputs and metadata before computing the
   approved intersection of starts across arms.
4. **Emref needs its own review boundary.** The operator authorized the
   shared selector correction. It can change working membership in
   `emref/gpu/protocol.py:153` and the scoring and reporting paths in
   `emref/gpu/engine.py:140,265,363`. The earlier handoff described a
   performance-only follow-up. The existing emref parity check in
   `analysis/validation_attempt.py` accepts an earlier stage-level PASS.
   Reconcile the changed scientific scope with the operator and require
   evidence on the exact emref candidate before using it. Preserve its
   failed first validation and existing charges.

## Verification record

The primary session ran 86 scientific unit tests, 45 controller tests
and 16 validation tests. All 147 existing tests passed. The additional
[review diagnostic](scripts/cnstad/audit_phase1bf.py) at `25f32f04`
reproduced the synthetic examples above. It prints measurements. A zero process
exit means the diagnostic completed. Its printed synthetic PASS results
illustrate defects in the acceptance checks.

Reproduce from the repository root in a CPU-only environment.

```sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
checks=gpu_agent/runs/flexref/eval/scripts/cnstad
python3 -IB -m unittest discover -s "$checks" -p 't_*_offline.py'
python3 -IB gpu_agent/tests/test_takeover.py
python3 -IB gpu_agent/tests/test_validation.py
python3 -IB "$checks/audit_phase1bf.py"
```

No new CNS runs, GPU work, campaign submissions, controller sessions or
held-out analysis were performed. The gate reproduction uses simulated
accounting in a disposable checkout. The separate reviewer used source
inspection only.

## Operator checkpoints

1. Review these findings and authorize scoped offline corrections. Keep
   scientific changes separate from frozen evaluator, collector, validation
   and submission changes. Preserve the protocol, historical records and
   approved statistical thresholds.
2. Turn the counterexamples into regression tests, repeat the synthetic
   comparisons and independently review the resulting diff. Resolve the
   emref scope and any genuinely unsupported CNS cases explicitly.
3. Keep STOP in place pending human scientific review, separate manifest
   approval and explicit resumption. GPU development and held-out validation
   each need their own authorization. Start with development-only evidence
   if approved. No held-out tuning or automatic retries.
