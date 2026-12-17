# perf: FAIL

- stage: emref
- checks: {'complete': False, 'util': True, 'speedup': False, 'memory': True}
- median_util: 78.5
- median_speedup: 2.2559565553340355
- max_mem_mib: 21374.0

| pair | module | gpu_seconds | n_gpus | gpu_name | util_median | mem_peak_mib | cpu_seconds | speedup |
|---|---|---|---|---|---|---|---|---|
| ApCe1_vs_surA | emref | 373.4 | 1 | NVIDIA RTX 6000 Ada Generation | 82 | 2.053e+04 | 1187 | 3.18 |
| LoGi1_m13_vs_lamB | emref | 388.7 | 1 | NVIDIA RTX 6000 Ada Generation | 78 | 2.109e+04 | 876.7 | 2.256 |
| OdMa2_vs_ompC_BAA_2469 | emref | 308.9 | 1 | NVIDIA RTX 6000 Ada Generation | 74 | 1.924e+04 | 695.9 | 2.253 |
| PeNi2_m89_vs_surA | emref | 340.2 | 1 | NVIDIA RTX 6000 Ada Generation | 79.5 | 1.849e+04 | 924.4 | 2.717 |
| PeNi4_m41_vs_lamB | emref | 395.9 | 1 | NVIDIA RTX 6000 Ada Generation | 65 | 2.111e+04 | 652 | 1.647 |
| RaCa15_vs_malE_BAA_2469 | emref | 353.4 | 1 | NVIDIA RTX 6000 Ada Generation | 80 | 1.644e+04 | 764.9 | 2.164 |
| RaCa2_vs_ompC_ATCC_25922 | emref | 314.5 | 1 | NVIDIA RTX 6000 Ada Generation | 75 | 1.746e+04 | 633.6 | 2.015 |
| TeBi1_m2_vs_ompC_ATCC_25922 | emref | 317.7 | 1 | NVIDIA RTX 6000 Ada Generation | 72.5 | 2.047e+04 | 670.1 | 2.109 |
| TeRu4_p59_vs_malE_BAA_2469 | emref | 416 | 1 | NVIDIA RTX 6000 Ada Generation | 76 | 2.001e+04 | 970.1 | 2.332 |
| TeRu4_p83_vs_malE_ATCC_25922 | emref | 384.1 | 1 | NVIDIA RTX 6000 Ada Generation | 80 | 1.98e+04 | 973.7 | 2.535 |
| TeRu4_vs_ompC_BAA_2469 | emref | 361.7 | 1 | NVIDIA RTX 6000 Ada Generation | 80 | 2.131e+04 | 862.1 | 2.384 |
| WiCa1_vs_malE_ATCC_25922 | emref | 338.5 | 1 | NVIDIA RTX 6000 Ada Generation | 79 | 2.137e+04 | 763.7 | 2.256 |
