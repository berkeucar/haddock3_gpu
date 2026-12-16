# stage0 CPU noise: D = cpu_reseed - cpu_orig (16 validation pairs)

Level metrics: margin = 1.5*SD(D). Distance metrics: the GPU may be no
farther from cpu_orig than cpu_reseed is (median shown). Produced by
eval/scripts/noise_table.py with evaluate.py's own constants.

## emref

| metric | type | primary | n | mean orig | mean D | SD(D) | 1.5 SD / median reseed | alarm at | ALARM | deterministic |
|---|---|---|---|---|---|---|---|---|---|---|
| em_air_median | level |  | 16 | 70.09 | +69.95 | 17.69 | 26.54 | 150 | no | no |
| em_frac_lrmsd5 | level |  | 16 | 0.01174 | +0.0003133 | 0.0008561 | 0.001284 | 0.2 | no | no |
| em_lrmsd_median | level |  | 16 | 30.3 | -0.0125 | 0.01965 | 0.02948 | 5 | no | no |
| em_lrmsd_q05 | level |  | 16 | 10.84 | -0.00835 | 0.02404 | 0.03606 | 5 | no | no |
| em_paired_dscore_median | level | yes | 16 | 0 | +5.964 | 1.715 | 2.572 | 150 | no | no |
| em_paired_lrmsd_median | distance | yes | 16 | 0 | +0.1611 | - | 0.1635 (zero on 0/16) | 5 | no | no |
| em_score_median | level | yes | 16 | -64.67 | +6.139 | 1.821 | 2.732 | 10 | no | no |
| em_score_q05 | level |  | 16 | -98.36 | +3.307 | 2.364 | 3.546 | 10 | no | no |

## flexref

| metric | type | primary | n | mean orig | mean D | SD(D) | 1.5 SD / median reseed | alarm at | ALARM | deterministic |
|---|---|---|---|---|---|---|---|---|---|---|
| fr_air_median | level |  | 16 | 74.39 | +13.46 | 6.907 | 10.36 | 150 | no | no |
| fr_frac_lrmsd5 | level |  | 16 | 0.01191 | -0.00643 | 0.005945 | 0.008917 | 0.2 | no | no |
| fr_lrmsd_median | level | yes | 16 | 30.33 | -0.2014 | 0.9115 | 1.367 | 5 | no | no |
| fr_lrmsd_q05 | level |  | 16 | 10.83 | +0.5511 | 0.8945 | 1.342 | 5 | no | no |
| fr_paired_dscore_median | level | yes | 16 | 0 | -3.942 | 4.004 | 6.006 | 150 | no | no |
| fr_paired_lrmsd_median | distance | yes | 16 | 0 | +15.72 | - | 15.43 (zero on 0/16) | 5 | **YES** | no |
| fr_score_median | level | yes | 16 | -132.3 | -2.865 | 4.728 | 7.092 | 10 | no | no |
| fr_score_q05 | level |  | 16 | -215.9 | -2.098 | 10.53 | 15.8 | 10 | **YES** | no |

## integration

| metric | type | primary | n | mean orig | mean D | SD(D) | 1.5 SD / median reseed | alarm at | ALARM | deterministic |
|---|---|---|---|---|---|---|---|---|---|---|
| best_lrmsd_to_orig | distance | yes | 16 | 1.232e-14 | +22.43 | - | 10.47 (zero on 0/16) | 5 | **YES** | no |
| best_model_score | level | yes | 16 | -106.3 | +1.617 | 12.14 | 18.2 | 10 | **YES** | no |
| n_clusters | level |  | 16 | 4.875 | +1 | 7.248 | 10.87 | 3 | **YES** | no |
| top_cluster_score | level | yes | 16 | -88.15 | -2.348 | 12.1 | 18.16 | 10 | **YES** | no |
| top_cluster_size | level |  | 16 | 4.312 | -0.6875 | 1.138 | 1.708 | 3 | no | no |

