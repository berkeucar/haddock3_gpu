# perf: PASS

- stage: rigidbody
- checks: {'complete': True, 'util': True, 'speedup': True, 'memory': True}
- median_util: 98.0
- median_speedup: 51.50208186000497
- max_mem_mib: 15572.0

| pair | module | gpu_seconds | n_gpus | gpu_name | util_median | mem_peak_mib | cpu_seconds | speedup |
|---|---|---|---|---|---|---|---|---|
| ApCe1_vs_surA | rigidbody | 370.5 | 1 | NVIDIA RTX 6000 Ada Generation | 99 | 1.151e+04 | 1.562e+04 | 42.16 |
| LoGi1_m13_vs_lamB | rigidbody | 241 | 1 | NVIDIA RTX 6000 Ada Generation | 99 | 1.557e+04 | 1.003e+04 | 41.61 |
| LoGi1_m13_vs_sltY_BAA_2469 | rigidbody | 384.6 | 1 | NVIDIA RTX 6000 Ada Generation | 99 | 9790 | 2.475e+04 | 64.34 |
| OdMa2_vs_ompC_BAA_2469 | rigidbody | 155.5 | 1 | NVIDIA RTX 6000 Ada Generation | 96 | 1.019e+04 | 8234 | 52.96 |
| PeNi2_m89_vs_surA | rigidbody | 198 | 1 | NVIDIA RTX 6000 Ada Generation | 98 | 1.003e+04 | 1.236e+04 | 62.41 |
| PeNi4_m41_vs_lamB | rigidbody | 139.9 | 1 | NVIDIA RTX 6000 Ada Generation | 95 | 1.344e+04 | 7242 | 51.78 |
| RaCa15_vs_malE_BAA_2469 | rigidbody | 193.3 | 1 | NVIDIA RTX 6000 Ada Generation | 98 | 9716 | 9903 | 51.22 |
| RaCa2A19K_vs_sltY_ATCC_25922 | rigidbody | 276.5 | 1 | NVIDIA RTX 6000 Ada Generation | 98 | 1.087e+04 | 1.961e+04 | 70.93 |
| RaCa2_vs_ompC_ATCC_25922 | rigidbody | 156.4 | 1 | NVIDIA RTX 6000 Ada Generation | 96 | 1.028e+04 | 7618 | 48.7 |
| RaCa2_vs_sltY_ATCC_25922 | rigidbody | 269.5 | 1 | NVIDIA RTX 6000 Ada Generation | 98 | 1.423e+04 | 1.94e+04 | 72.01 |
| RaCa2_vs_sltY_BAA_2469 | rigidbody | 272.3 | 1 | NVIDIA RTX 6000 Ada Generation | 98 | 1.278e+04 | 1.932e+04 | 70.96 |
| TeBi1_m2_vs_ompC_ATCC_25922 | rigidbody | 161.4 | 1 | NVIDIA RTX 6000 Ada Generation | 96 | 1.016e+04 | 7419 | 45.96 |
| TeRu4_p59_vs_malE_BAA_2469 | rigidbody | 278.4 | 1 | NVIDIA RTX 6000 Ada Generation | 98 | 1.216e+04 | 1.3e+04 | 46.72 |
| TeRu4_p83_vs_malE_ATCC_25922 | rigidbody | 268.7 | 1 | NVIDIA RTX 6000 Ada Generation | 98 | 1.045e+04 | 1.255e+04 | 46.72 |
| TeRu4_vs_ompC_BAA_2469 | rigidbody | 253.9 | 1 | NVIDIA RTX 6000 Ada Generation | 98 | 1.219e+04 | 1.124e+04 | 44.28 |
| WiCa1_vs_malE_ATCC_25922 | rigidbody | 168.4 | 1 | NVIDIA RTX 6000 Ada Generation | 98 | 1.006e+04 | 9266 | 55.02 |
