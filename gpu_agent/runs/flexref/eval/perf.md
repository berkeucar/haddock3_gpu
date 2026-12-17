# perf: PASS

- stage: flexref
- checks: {'complete': True, 'util': True, 'speedup': True, 'memory': True}
- median_util: 100.0
- median_speedup: 16.10935995032054
- max_mem_mib: 21328.0

| pair | module | gpu_seconds | n_gpus | gpu_name | util_median | mem_peak_mib | cpu_seconds | speedup |
|---|---|---|---|---|---|---|---|---|
| ApCe1_vs_surA | flexref | 2916 | 1 | NVIDIA GeForce RTX 3090 | 100 | 1.756e+04 | 5.289e+04 | 18.14 |
| LoGi1_m13_vs_lamB | flexref | 2262 | 1 | NVIDIA GeForce RTX 3090 | 100 | 2.13e+04 | 3.632e+04 | 16.06 |
| LoGi1_m13_vs_sltY_BAA_2469 | flexref | 4006 | 1 | NVIDIA GeForce RTX 3090 | 100 | 2.067e+04 | 8.401e+04 | 20.97 |
| OdMa2_vs_ompC_BAA_2469 | flexref | 1832 | 1 | NVIDIA GeForce RTX 3090 | 100 | 1.467e+04 | 2.871e+04 | 15.67 |
| PeNi2_m89_vs_surA | flexref | 2535 | 1 | NVIDIA GeForce RTX 3090 | 100 | 1.465e+04 | 4.037e+04 | 15.92 |
| PeNi4_m41_vs_lamB | flexref | 1562 | 1 | NVIDIA GeForce RTX 3090 | 100 | 1.764e+04 | 2.569e+04 | 16.45 |
| RaCa15_vs_malE_BAA_2469 | flexref | 2137 | 1 | NVIDIA GeForce RTX 3090 | 100 | 1.662e+04 | 3.454e+04 | 16.16 |
| RaCa2A19K_vs_sltY_ATCC_25922 | flexref | 3472 | 1 | NVIDIA GeForce RTX 3090 | 100 | 2.133e+04 | 6.777e+04 | 19.52 |
| RaCa2_vs_ompC_ATCC_25922 | flexref | 1674 | 1 | NVIDIA GeForce RTX 3090 | 100 | 1.623e+04 | 2.624e+04 | 15.67 |
| RaCa2_vs_sltY_ATCC_25922 | flexref | 3442 | 1 | NVIDIA GeForce RTX 3090 | 100 | 2.097e+04 | 6.885e+04 | 20 |
| RaCa2_vs_sltY_BAA_2469 | flexref | 3321 | 1 | NVIDIA GeForce RTX 3090 | 100 | 2.067e+04 | 6.555e+04 | 19.74 |
| TeBi1_m2_vs_ompC_ATCC_25922 | flexref | 1761 | 1 | NVIDIA GeForce RTX 3090 | 100 | 1.633e+04 | 2.754e+04 | 15.64 |
| TeRu4_p59_vs_malE_BAA_2469 | flexref | 2942 | 1 | NVIDIA GeForce RTX 3090 | 100 | 2.103e+04 | 4.459e+04 | 15.16 |
| TeRu4_p83_vs_malE_ATCC_25922 | flexref | 2932 | 1 | NVIDIA GeForce RTX 3090 | 100 | 2.123e+04 | 4.497e+04 | 15.34 |
| TeRu4_vs_ompC_BAA_2469 | flexref | 2642 | 1 | NVIDIA GeForce RTX 3090 | 100 | 1.872e+04 | 3.919e+04 | 14.83 |
| WiCa1_vs_malE_ATCC_25922 | flexref | 1757 | 1 | NVIDIA GeForce RTX 3090 | 100 | 1.421e+04 | 3.273e+04 | 18.62 |
