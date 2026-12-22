# Phase 1B-G offline corrections

**Status — paused for operator review.** The starting point was `0ee67b25`
and the [Phase 1B-F review](PHASE_1B_F_REVIEW.md). The reference is the
CPU/CNS procedure at `3105ef38`. Phase 1B-G changes the optional GPU code
and protects future measurements. No CPU recipes, gate thresholds, live
results, validation charges or approvals changed.

## Scientific changes

| Finding | Correction and synthetic evidence |
|---|---|
| Unequal free-atom masks overwrote atom zero | `batch_md.py` maps each real atom to a unique solver slot. The same quadratic now reaches x₀ = 1 alone and in both batch orders. Tests compare intermediate trials, final coordinates, values and statuses for several masks and splits. Status 131 still means an evaluation limit. It alone cannot establish a scientific failure. |
| Failed or singular solves could produce finite positions | `batch_tad.py` retains a failure flag per model across substeps and graph replays. An invalid factor never reaches the solve. A dummy row allows graph completion and the driver rejects the batch. There is no regularization. Both paths check the solution and kinetic energy. Tests inject a failed intermediate factorization and a nonfinite fourth solve. Isolated degenerate bases are rejected before dynamics. |
| Missing CNS cooling stop | After every cooling cycle the scalar and batch drivers evaluate the full potential at the resulting positions. They stop above 99,999,999 or on nonfinite energy. The check includes intra-group interactions and the current restraints. A 17-row CPU tensor test compares the chunked endpoint against a full potential calculation. It exercises two chunks of eight and a final single row. |
| Skipped stages and zero scales | The final minimization retains the last applied interaction and restraint settings. Hot-stage zeros remain zero until a cooling script floors them. Fixed-coordinate CNS rescoring derives retained switches independently of the GPU schedule. Final scoring uses the final class scale, including its cool3 zero replacement when applicable. Tests cover all 16 stage combinations and zero versus small positive values. |
| Unsupported inputs | Both refinement paths reject unmatched restraint endpoints before partitioning. A genuinely empty class remains distinguishable. The velocity stream requires a signed 32-bit seed. A forest with no joints integrates through both scalar and batched paths. |

The synthetic minimization uses the production batched solver with a
controlled objective. The endpoint comparison tests two implementations
of the potential on synthetic tensors. Neither test establishes agreement
of full forced trajectories with CNS. GPU floating-point arithmetic, pair
precision and accumulation order can still differ. Bounded endpoint lists
reduce transient allocation at the cost of extra pair builds. No claim
about runtime or compliance with the 48 GB ceiling follows from CPU tests.

## Evidence and review safeguards

- Surface area uses the absolute 5 Å² tolerance in STATS_PLAN §6.
  Undefined Pearson correlation cannot pass. This includes a constant
  series on either side, even when both are identical. A scientifically
  justified exception would require a separate human decision.
- Each candidate needs its own development parity calculation. Only the
  dedicated worker in an authorized allocation can supply evidence. The
  receipt covers the two development pairs, model inventories, copied
  inputs, CNS outputs, per-pair results, device metadata, worker, committed
  source tree and combined table. Failed, superseded, late, linked or
  substituted evidence cannot unlock validation. An earlier emref parity
  PASS cannot be reused.
- Both validation workers require GPU logs, prepared seed and model
  identities, unique score, energy and coordinate records, matching
  alpha-carbon keys and the terminal END record. Pairing uses the verified
  initial-structure remark. The approved common-start intersection across
  arms remains unchanged.
- A future successful execution records the verified evidence in its job.
  The frozen evaluator records each JSON report digest once, including
  FAIL and REVIEW. Merely changing a report or replacing a table and its
  companion receipt cannot advance a gate. The controls rely on the trusted
  ledger, approved tools and operator-controlled checkout. They cannot
  protect against an administrator rewriting those records.
- A separate Codex reviewer inspected the implementation without launching
  workloads. Follow-up work covered peak allocation risk, the final scalar
  acceleration, editable verdicts, paired receipt substitution, missing
  worker measurements, truncated models and device identification.

## Offline verification

The synthetic suites passed 100 scientific checks, 51 controller tests
and 20 evaluation and validation tests. After tightening device metadata,
the new device cases and three controller tests using dummy allocations
were also exercised separately.

Run from the checkout root in a CPU-only environment. The controller
tests create disposable checkouts with simulated Slurm, device and
scientific executables. The historical `audit_phase1bf.py` reproduces the
old observations at `25f32f04`. The regression suites below test the fixes.

```sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
checks=gpu_agent/runs/flexref/eval/scripts/cnstad
python3 -IB -m unittest discover -s "$checks" -p 't_*_offline.py'
python3 -IB gpu_agent/tests/test_takeover.py
python3 -IB gpu_agent/tests/test_validation.py
```

## For human review

All corrections and tests are AI-written. Inspect the changes against
`sa_ltad_hightemp.cns`, `sa_ltad_cool{1,2,3}.cns`, `read_data.cns` and
`flexref.cns`, particularly the cooling energy, retained interaction
weights, switches and class scales. Confirm the unsupported-input handling
and the new evidence requirements in [the operator guide](../../../README.md).
Review the shared selector's effect on emref before any work on that
candidate. Its scope goes beyond the earlier performance-only handoff.

No CNS execution, CUDA capture, GPU measurements, validation runs or
held-out analysis took place. The historical flexref score discrepancy
remains unexplained. Original flexref remains blocked, rigidbody remains
failed and the failed emref validation remains charged. The 12 development
tries for `flexref_v2` remain unused. Human scientific review, frozen
manifest renewal, resumption, development and held-out validation remain
separate decisions.
