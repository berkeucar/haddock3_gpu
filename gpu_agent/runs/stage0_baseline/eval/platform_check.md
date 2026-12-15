# stage0 platform check and reseed proof: PeNi4_vs_ompC_ATCC_25922

try dir: `runs/stage0_baseline/try_001_20261214-233951`  
original run: `/projects/amp/bucar/MOA/more_sampling_runs/work/a1/62e71f25c3c898bab84abcf9e950d9/haddock_run`

## A. emref re-run with the original seeds on hpce705

models compared: 400 / 400 (missing: 0)
- same starting structure: 400
- REMARK block identical (all energies, score, BSA, desolv; the run date and the step-folder prefix of the start path are ignored): 400
- coordinates bit-identical: 400
- max |coordinate difference|: 0.000 A
- max |REMARK value difference|: 0
- max |HADDOCK score difference|: 0

- score difference new-orig: mean 0, SD 0, n nonzero 0

## B. flexref reseed proof (first 10 seletop models, seeds +20000)

| model | start | original seed | seed used (source) | +20000? | score orig | score new | max coord diff (A) |
|---|---|---|---|---|---|---|---|
| 1 | rigidbody_2232.pdb | 3149 | 23149 (.inp) | yes | -100.95 | -100.39 | 26.07 |
| 2 | rigidbody_5219.pdb | 6136 | 26136 (io.json) | yes | -196.63 | -98.19 | 28.04 |
| 3 | rigidbody_8501.pdb | 9418 | 29418 (io.json) | yes | -59.80 | -77.00 | 20.44 |
| 4 | rigidbody_1619.pdb | 2536 | 22536 (io.json) | yes | -138.82 | -82.57 | 14.92 |
| 5 | rigidbody_7885.pdb | 8802 | 28802 (io.json) | yes | -56.75 | -75.06 | 17.66 |
| 6 | rigidbody_2931.pdb | 3848 | 23848 (io.json) | yes | -63.31 | -113.31 | 24.62 |
| 7 | rigidbody_5571.pdb | 6488 | 26488 (io.json) | yes | -96.09 | -105.06 | 23.92 |
| 8 | rigidbody_8326.pdb | 9243 | 29243 (io.json) | yes | -80.84 | -43.93 | 24.35 |
| 9 | rigidbody_1455.pdb | 2372 | 22372 (io.json) | yes | -108.08 | -73.45 | 29.74 |
| 10 | rigidbody_598.pdb | 1515 | 21515 (io.json) | yes | -91.42 | -93.16 | 20.71 |

reseed proof: PASS (every .inp seed is the original +20000 and every model differs from the original)

