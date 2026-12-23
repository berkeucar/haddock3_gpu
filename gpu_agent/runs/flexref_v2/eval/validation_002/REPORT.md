# Flexref v2 held-out validation 2

**Execution failed. Gates 2 and 3 were not run.** Six of the 16 pair
commands returned zero. Three stopped during dynamics and one failed
during preparation. The remaining six never started because their
workers had already stopped. No complete panel or verified tables exist.

Slurm recorded job `9987046` as `FAILED` with exit `1:0` after
2 h 30 min 44 s on 2026-12-23. The parent worker waited for all four
lanes and propagated the failure to Slurm. The ledger records a failed
execution in shared slot 2 of 3. No retry was submitted.

## Candidate and allocation

- The operator authorized `0374885c`. The job used source tree
  `6cb2f199e046f86b652839c7090b87bbcf547f0f`, matching the
  [try 5 Gate 1 PASS](../try_005/parity.md). At launch, HEAD was
  `bd58a786`, which added the submission records only.
- The [job](../../validation_002_20261222-093355/job.sbatch) ran on
  dlhost13 in gpuA6000 with four NVIDIA RTX A6000s, driver 580.95.05,
  16 CPU cores, 128 GiB of host memory and a six-hour limit.
- The [command](../../validation_002_20261222-093355/cmd.sh) used the
  frozen worker. Each pair was assigned 400 original starts with the
  original seeds. The full 16-pair inventory is required for both gates.

## Where execution stopped

| GPU | Pair commands returning zero | First failed pair | Failure | Unstarted |
|---|---:|---|---|---:|
| 0 | 2 | WiCa1_vs_malE_ATCC_25922 | Preparation denied permission to write | 1 |
| 1 | 2 | LoGi1_m13_vs_lamB | TAD solve check, batch 1, row 67 | 1 |
| 2 | 1 | TeRu4_p83_vs_malE_ATCC_25922 | TAD solve check, batch 2, row 164 | 2 |
| 3 | 1 | ApCe1_vs_surA | TAD solve check, batch 1, row 44 | 2 |

Batch numbers start at one and row indices at zero. All three numerical
failures followed a logged completion of cool2 in the affected batch.
During cool3, [the driver](../../../../../src/haddock/modules/refinement/flexref/gpu/batch_md.py#L298)
checked the solver immediately after CUDA graph replay, before accepting
the proposed step or testing that proposal's neighbor displacement.
[The solver](../../../../../src/haddock/modules/refinement/flexref/gpu/batch_tad.py#L244)
uses one flag for factorization errors, nonfinite factors, nonfinite
accelerations and nonfinite kinetic energy. The logs do not distinguish
these causes or establish that the neighbor list was involved.

On GPU 0, [preparation](../../../stage0_baseline/eval/scripts/prep_arm.py#L196)
raised `PermissionError` (errno 13) while reopening the attempt-local
`run/02_seletop/io.json` to write seed metadata. This occurred before
that pair's GPU command started. The underlying access problem is unknown.
No permissions, reference files or run outputs were changed to work around it.

The 13 completed batch summaries recorded a maximum accepted TAD
displacement of 0.49999975 Å. One periodic pre-step diagnostic exceeded
1 Å. There is no accepted-step summary for any failed batch. The largest
whole-job GPU memory sample was 38,202 MiB on device 3, which already
showed 17,487 MiB in use before its first command. The reported exceptions
did not indicate out-of-memory failures. These observations are for
diagnosis only. No partial-panel statistics or performance tests were run.

## Evidence

The [Slurm output](../../validation_002_20261222-093355/slurm.out) records
lane assignments and command results. The original logs and raw samples
remain under `runs/flexref_v2/validation_002_20261222-093355/` in the live
checkout. The hashes below identify the local evidence.

| Record | SHA-256 |
|---|---|
| `attempt.json` | `ff56567f8758fd437857dd85f96190ef13c09870111d555ce258830034b213bd` |
| `gpu_util.csv` | `bb73be0bda5facff6687e19abb8f8c29f78a39046642d4865856b2b299b7a66c` |
| GPU 0 failed pair, `prep.log` | `9450b90738245374fb103b9102be072deb352cbaec875cbcf0f6d29035867220` |
| GPU 1 failed pair, `run/log` | `625482558d1720cb91956346efcacc04dfe8e470bef68c3513c5941f7ed534ad` |
| GPU 2 failed pair, `run/log` | `c43a7e591c3a75bcc038343bcc38e8e9987955a10b3d9583841c592afc1d4fd0` |
| GPU 3 failed pair, `run/log` | `229ffa92d7d248d3e85e7a5f5083b1b422cba279ea306be23ed3f92cd762bcf4` |

## For human review

The CPU/CNS reference remains `3105ef38`. The AI-written GPU candidate
passed fixed-coordinate parity. The [development review](../NEIGHBOR_REVIEW.md)
describes the CPU tolerance, GPU search precision and trial-step checks.
The incomplete validation cannot establish speedup or equivalence of
the dynamics. The predecessor's Gate 3 failure and blocked status stand.

Investigate the numerical check and preparation failure separately before
considering the last slot. Keep held-out outputs out of development.
The current rules require explicit authorization and the same candidate
for any retry. A source correction would require a separately approved
revision. Scientific acceptance remains with the operator.
