# stats: FAIL

- stage: flexref
- n_validation_pairs: 16
- missing_primary: []
- noise_alarms: ['fr_paired_lrmsd_median']
- alpha: 0.05
- margin_k: 1.5
- holm: True

| metric | type | primary | n_pairs | complete | deterministic | mean_d_gpu | sd_d_gpu | sd_d_cpu | margin | noise_alarm | alarm_at | p_bias | p_tost | p_disp | p_bias_report_only | disp_ratio | pass_ | p_bias_adj | p_disp_adj | median_gpu | median_cpu | tolerance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fr_air_median | level | False | 16 | True | False | -10.46 | 5.709 | 6.907 | 10.36 | False | 150 | 3.052e-05 | 0.527 | 0.9417 | nan | 0.8255 | False | nan | nan | nan | nan | nan |
| fr_frac_lrmsd5 | level | False | 16 | True | False | 0.003755 | 0.01177 | 0.005945 | 0.008917 | False | 0.2 | 0.3653 | 0.04995 | 0.469 | nan | 0.3138 | True | nan | nan | nan | nan | nan |
| fr_lrmsd_median | level | True | 16 | True | False | -0.6496 | 1.193 | 0.9115 | 1.367 | False | 5 | 0.05768 | 0.0147 | 0.02884 | nan | 2.163 | True | 0.05768 | 0.05768 | nan | nan | nan |
| fr_lrmsd_q05 | level | False | 16 | True | False | -1.075 | 2.059 | 0.8945 | 1.342 | False | 5 | 0.0654 | 0.3059 | 0.0145 | nan | 1.952 | False | nan | nan | nan | nan | nan |
| fr_paired_dscore_median | level | True | 16 | True | False | -10.66 | 5.735 | 4.004 | 6.006 | False | 150 | 6.104e-05 | 0.9973 | 0.001343 | nan | 3.128 | False | 0.0001831 | 0.005371 | nan | nan | nan |
| fr_paired_lrmsd_median | distance | True | 16 | True | False | nan | nan | nan | nan | True | 5 | nan | nan | 1 | nan | 0.8585 | True | nan | 1 | 13.25 | 15.43 | nan |
| fr_score_median | level | True | 16 | True | False | -10.06 | 5.417 | 4.728 | 7.092 | False | 10 | 9.155e-05 | 0.9776 | 0.001343 | nan | 2.61 | False | 0.0001831 | 0.005371 | nan | nan | nan |
| fr_score_q05 | level | False | 16 | True | False | -4.491 | 12.23 | 10.53 | 15.8 | True | 10 | 0.1439 | 0.00107 | 0.2983 | nan | 1.147 | True | nan | nan | nan | nan | nan |
