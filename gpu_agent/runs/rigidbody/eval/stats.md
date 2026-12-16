# stats: FAIL

- stage: rigidbody
- n_validation_pairs: 16
- missing_primary: []
- noise_alarms: []
- alpha: 0.05
- margin_k: 1.5
- holm: True

| metric | type | primary | n_pairs | complete | deterministic | mean_d_gpu | sd_d_gpu | sd_d_cpu | margin | noise_alarm | alarm_at | p_bias | p_tost | p_disp | p_bias_report_only | disp_ratio | pass_ | p_bias_adj | p_disp_adj |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rb_score_median | level | False | 16 | True | False | -0.06723 | 0.1727 | 0.2023 | 0.3035 | False | 10 | 0.4037 | 3.22e-05 | 0.5699 | nan | 0.1064 | True | nan | nan |
| rb_score_q01 | level | False | 16 | True | False | -0.1581 | 0.8004 | 0.8504 | 1.276 | False | 10 | 0.4637 | 2.607e-05 | 0.5699 | nan | 0.6121 | True | nan | nan |
| rb_score_q05 | level | True | 16 | True | False | 0.02483 | 0.4465 | 0.4805 | 0.7208 | False | 10 | 0.8603 | 7.99e-06 | 0.7981 | nan | 0.2802 | True | 1 | 1 |
| rb_top4pct_air_median | level | False | 16 | True | False | -5.315 | 25.07 | 40.57 | 60.86 | False | 150 | 0.6322 | 1.195e-07 | 0.9909 | nan | 0.7321 | True | nan | nan |
| rb_top4pct_frac_lrmsd5 | level | False | 16 | True | False | -0.00125 | 0.01271 | 0.009639 | 0.01446 | False | 0.2 | 0.7029 | 0.0004229 | 0.2625 | nan | 0 | True | nan | nan |
| rb_top4pct_lrmsd_median | level | True | 16 | True | False | 0.05667 | 3.236 | 2.216 | 3.324 | False | 5 | 0.5619 | 0.0005369 | 0.0107 | nan | 1.544 | False | 1 | 0.03209 |
| rb_top4pct_lrmsd_q05 | level | False | 16 | True | False | -0.3217 | 2.58 | 2.419 | 3.628 | False | 5 | 0.2979 | 6.199e-05 | 0.609 | nan | 0.8626 | True | nan | nan |
| rb_top4pct_score_median | level | True | 16 | True | False | -0.1319 | 0.3943 | 0.5914 | 0.8871 | False | 10 | 0.2979 | 7.304e-07 | 0.9123 | nan | 0.2849 | True | 0.8936 | 1 |
