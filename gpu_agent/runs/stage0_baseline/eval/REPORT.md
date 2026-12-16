# stage0_baseline — CPU noise baseline: results

Written 2026-12-16 by the agent (session 9). All numbers come from the frozen
`analysis/collect_metrics.py` on the 16 validation pairs; the noise table is
`noise.md` / `noise.csv` (script `scripts/noise_table.py`, which uses
`evaluate.py`'s own constants and functions).

## What was run
- **Platform check** (try_001, dev pair PeNi4, `platform_check.md`): emref from
  the original 03_flexref models with the ORIGINAL seeds on hpce705
  (E7-8867 v3) reproduces the original 05_emref (Xeon Gold 6150) **bit for
  bit**: 400/400 models identical REMARKs and coordinates. hpce705 adds no
  machine component, so cpu_reseed − cpu_orig is pure seed noise.
- **Reseed proof** (same try): first 10 flexref models with seeds +20,000 —
  every CNS `.inp` seed is the original +20,000 and every model differs from
  the original (max coord diff 15–30 Å). PASS.
- **flexref → end**, 16 pairs, from the original 02_seletop (400 models), seeds
  +20,000, unmodified 2026.5.0 on hpce705: 16/16 rc=0 (6 lanes, started 2026-12-14 23:52, all done by 2026-12-16 morning).
- **emref only**, 16 pairs, from the original 03_flexref, seeds +20,000: 16/16.
- rigidbody: no CPU job (seed sets A/B of the original run, per the plan).

## Noise, D = cpu_reseed − cpu_orig, 16 pairs (primary metrics marked *)

### flexref
| metric | mean D | SD(D) | margin 1.5 SD | alarm at | alarm |
|---|---|---|---|---|---|
| fr_score_median * | −2.87 | 4.73 | 7.09 | 10 | no |
| fr_paired_dscore_median * | −3.94 | 4.00 | 6.01 | 150 (see bug note) | no (also no at 10) |
| fr_lrmsd_median * | −0.20 | 0.91 | 1.37 | 5 | no |
| fr_paired_lrmsd_median * (distance) | — | — | median reseed 15.43 Å | 5 | **YES** |
| fr_score_q05 | −2.10 | 10.53 | 15.80 | 10 | **YES** |
| fr_lrmsd_q05 | +0.55 | 0.89 | 1.34 | 5 | no |
| fr_air_median | +13.46 | 6.91 | 10.36 | 150 | no |
| fr_frac_lrmsd5 | −0.0064 | 0.0059 | 0.0089 | 0.2 | no |

### emref
| metric | mean D | SD(D) | margin 1.5 SD | alarm |
|---|---|---|---|---|
| em_score_median * | +6.14 | 1.82 | 2.73 | no |
| em_paired_dscore_median * | +5.96 | 1.71 | 2.57 | no |
| em_paired_lrmsd_median * (distance) | — | — | median reseed 0.164 Å | no |
| em_score_q05 | +3.31 | 2.36 | 3.55 | no |
| em_lrmsd_median | −0.013 | 0.020 | 0.029 | no |
| em_lrmsd_q05 | −0.008 | 0.024 | 0.036 | no |
| em_air_median | +69.95 | 17.69 | 26.54 | no |
| em_frac_lrmsd5 | +0.0003 | 0.0009 | 0.0013 | no |

### integration (flexref onward)
| metric | mean D | SD(D) | margin 1.5 SD | alarm |
|---|---|---|---|---|
| top_cluster_score * | −2.35 | 12.10 | 18.16 | **YES** (>10) |
| best_model_score * | +1.62 | 12.14 | 18.20 | **YES** (>10) |
| best_lrmsd_to_orig * (distance) | — | — | median reseed 10.47 Å | **YES** (>5) |
| top_cluster_size | −0.69 | 1.14 | 1.71 | no |
| n_clusters | +1.00 | 7.25 | 10.87 | **YES** (>3) |

**Deterministic metrics: none.** Every metric in all three stages moves under
reseeding. emref in particular is NOT deterministic under reseeding, although
the same seeds reproduce it bit for bit (platform check A). Seed check for
emref: same seed → identical (400/400); seed +20,000 → different on every pair.

## Interpretation (checked, not assumed)
- **The flexref/integration alarms are real CPU noise, not a broken
  baseline.** On dev pair PeNi4 (not validation), the ORIGINAL flexref moves
  the peptide a median 14.2 Å (IQR 10.5–16.8) from its own rigidbody start
  (40 models). Two independent seeds of that trajectory therefore land ~15 Å
  apart, which is what fr_paired_lrmsd_median shows. The level distributions
  agree (mean D of fr_lrmsd_median −0.2 Å, fr_frac_lrmsd5 −0.006), as they
  should for an unbiased re-run. Integration best_lrmsd_to_orig is bimodal
  per pair: 3–11 Å on 9 pairs, 19–70 Å on 7 (the top cluster switches to a
  different pose).
- **emref's mean shift (+6 score, +70 AIR) has a known cause:** with
  `npart=2` random restraint removal the AIR working set is drawn from the
  seed. The original emref reuses the flexref model's seed, so it sees the
  same half of the restraints the model was refined against; a reseeded emref
  draws a different half, half of which were the unenforced test set during
  flexref, so AIR rises. The margins use SD(D) only, so the shift does not
  enter them; it is reported so it is not mistaken for a bug.

## Consequence for the gates (no action needed now)
Where a primary margin or distance median is above NOISE_ALARM, evaluate.py
returns REVIEW (exit 2) instead of PASS when the GPU would otherwise pass.
That is now certain to happen for flexref (fr_paired_lrmsd_median) and for
integration (all three primaries) if those GPU stages pass. I will follow the
brief (email action-needed, ledger blocked) when that happens; the user may
want to decide now whether alarms caused by genuinely noisy CPU stages should
be accepted.

## Issues found in frozen files (not edited)
1. `analysis/evaluate.py::family()` checks substrings in the order frac,
   lrmsd, air, score, so `*_paired_dscore_*` ("p-**air**-ed") is classed
   as **air**: alarm 150 instead of 10, deterministic tolerance 2.0 instead
   of 1.0. No effect on any current number (fr 6.0 and em 2.6 are below 10
   either way, and neither stage is deterministic), but it would matter if a
   paired score margin landed between 10 and 150.
2. Heads-up, flexref perf vs `VALIDATION_HOURS=6`: the 16 validation pairs
   took 200 h of 10-core CPU flexref wall time. One 6-h validation job covering
   all 16 needs ≥33× speedup, not the 5× of Gate 2 (≥17× with 2 concurrent
   GPUs, if a validation submission may span two jobs). Not a problem yet; I
   will say so before submitting if the GPU path lands between 5× and 33×.

## For human review
stage0 contains no GPU energy/restraint code. What a scientist should check:
- `scripts/prep_arm.py` / `run_arm.sh`: how the reseeded runs were built from
  the original 02_seletop / 03_flexref (jsonpickle decode/re-encode of
  io.json, seed +20,000 per model). Tested by the reseed proof (every .inp
  seed = original + 20,000) and the platform check (original seeds →
  bit-identical emref).
- `scripts/noise_table.py`: reproduces evaluate.py's margin and alarm logic
  (imports its constants and `family`/`mtype`); compare with
  `evaluate.py::cmd_stats`.
