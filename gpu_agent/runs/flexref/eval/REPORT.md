# flexref GPU port — verdict: FAIL (Gate 3), with a scientific question for the user

Written by an AI agent; not yet reviewed by a human. Branch `gpu-dev`
(cut from `3105ef38`). GPU path behind the flexref parameter `gpu`
(default false; CNS stays the default and the reference). Validation run:
`runs/flexref/validation_001_20261216-222622` (Slurm 9980650, 3× RTX 3090
on dlhost10, 4 h 27 min, 16/16 held-out pairs, 400 models each, rc 0).
src snapshot commit `af718df`. Verdict from the frozen `analysis/evaluate.py`
(stats exit 1 = FAIL); I computed nothing by hand and changed no threshold.

## Gate 1 — parity: PASS (earlier, unchanged since)
240 models, 2 dev pairs, every term (bonds, angles, improper, dihe, vdw, elec,
air, desolv, bsa, score) within tolerance, Pearson r = 1.000 (`parity.md`).
So the scoring function and all energy terms are correct **on given
coordinates**; the Gate-3 failure below is in the trajectories, not the energies.

## Gate 2 — performance: PASS
16 validation pairs, GPU utilisation sampled at 1 Hz over the module's own log
window (`perf.md`):
- median speedup **16.1×** (range 14.8–21.0; CPU = original 10-core stage time)
- median GPU utilisation **100 %** (every pair)
- peak memory **21.3 GiB** (< 23 GiB; fits an RTX 3090; allocator capped at 20.5)

## Gate 3 — statistics: FAIL
16 pairs, three arms (STATS_PLAN §3): `cpu_orig` = original seed set,
`cpu_reseed` = original seeds +20,000, `gpu` = GPU from the original seletop
with the original seeds. Margin = 1.5 × SD(cpu_reseed − cpu_orig) per metric
(`stats.md`). Primary metrics:

| primary metric | type | mean GPU−orig | margin | p_bias(adj) | TOST | p_disp(adj) | PASS |
|---|---|---|---|---|---|---|---|
| **fr_score_median** | level | **−10.06** | 7.09 | 1.8e-4 | 0.98 | 5.4e-3 | **no** |
| **fr_paired_dscore_median** | level | **−10.66** | 6.01 | 1.8e-4 | 1.00 | 5.4e-3 | **no** |
| fr_lrmsd_median | level | −0.65 | 1.37 | 0.058 | 0.015 | 0.058 | yes |
| fr_paired_lrmsd_median | distance | gpu 13.25 vs cpu 15.43 | — | — | — | 1.00 | yes (noise-alarmed) |

The two **score** metrics fail: the GPU produces HADDOCK scores ~10 kcal/mol
**lower (better)** than the CNS original, both as a per-pair median
(`fr_score_median`) and model-by-model from the identical start
(`fr_paired_dscore_median`, the sharpest test). The reseed noise SD is ~4–4.7,
so this is a **~2.2σ systematic bias**, well outside the 6–7 margin, and the
equivalence (TOST) test rejects. Per-model paired over all 6,392 model pairs:
median −10.3 kcal. It is broad, not a few outliers: 15/16 pairs have a negative
(better) median score difference. The two L-RMSD metrics pass — the GPU models
are **not** farther from the reference than a CPU reseed is (slightly closer,
−0.65 Å); `fr_paired_lrmsd_median` carries a noise alarm (reseed median 15.4 Å
≫ the 5 Å alarm) but still passes, as expected from stage0.

### Where the better score comes from (diagnostic, not a gate)
Median over the 16 pairs of (gpu − cpu_orig) per term:

| term | Δ | in score? |
|---|---|---|
| vdw | −2.95 | yes (w 1.0) |
| elec | −3.79 | yes (w 1.0) |
| air | −10.2 | yes (w 0.1 → −1.0) |
| desolv | −2.86 | yes (w 1.0) |
| bsa | **+77.5 Å²** | ~0 weight |
| angles | +16.1 | no (bonded strain) |
| improper | +23.8 | no (bonded strain) |

The GPU peptide **packs tighter into the interface**: ~78 Å² more buried
surface, better van der Waals, electrostatics, desolvation and restraint
satisfaction, at the cost of higher backbone bonded strain (angles +16,
impropers +24 kcal/mol — not scored). The score improves because the scored
nonbonded/restraint terms all improve together.

### Most likely cause — a known, documented deviation
flexref's `sa_ltad` stages each start by **reassigning** Cartesian Maxwell
velocities, and CNS's `reassign true` injects them at a very high effective
temperature (measured from CNS logs: hot 5.0e5 K, cool1 5.7e5 K, cool2 1.9e5 K,
cool3 0.8 K), which the tcoupling thermostat erases over ~5–10 steps. The GPU
path instead draws Maxwell velocities **at the stage bath temperature** (a
known deviation flagged in TAD_NOTES and the try-9-era PROGRESS, judged
negligible at the time). A calmer stage start gives the forming interface less
thermal disruption, so the peptide settles into a tighter, better-scoring
pose. This matches the observed pattern (more BSA + better nonbonded) and the
size dependence: the dev pair PeNi4 (3,542 atoms, 15-res peptide, no
proline/disulfide) shows only −4.3 kcal paired (within margin); the larger,
more flexible validation peptides (6,000+ atoms, prolines, disulfides, 21–30
residues) show −10.7. The effect grows with how much the peptide can rearrange.
This is a hypothesis consistent with the data, not a proven mechanism.

### Why it is a FAIL, and what could change it
- The gate measures **equivalence to CNS**, and the GPU is not equivalent: it
  is systematically, reproducibly better-scoring. This is a clean bias
  failure, not the borderline dispersion artifact that failed rigidbody — the
  effect is 2σ and the plan's power simulation (STATS_PLAN §4) reliably detects
  a ≥1σ bias.
- The GPU is **not worse**: scores better, L-RMSD equivalent, fast, fits one
  GPU. Whether a GPU refinement that lands systematically better-scoring,
  equally-near-native structures is acceptable — or must reproduce CNS's
  thermal protocol — is a **scientific judgment for a human**, not something
  the gate or I decide.
- The candidate principled change is to reproduce CNS's high-temperature
  velocity reassignment at stage starts (`cns_reassign`, reconstructed earlier
  but **not verified on the full system**). It would make the dynamics more
  faithful to CNS and plausibly remove the bias. I did **not** apply it and
  re-validate on my own: the dev-pair bias is within margin, so I cannot
  confirm a fix there, and confirming it on the held-out panel would be tuning
  on validation (forbidden, STATS_PLAN §7.2). I have 2 tries and 2 validations
  left but will not spend them chasing this gate without the user's steer.

This stage is recorded **blocked — awaiting review** (ledger), and an
`action-needed` email asks the user to decide (answer in `state/DECISIONS.md`):
(a) accept the better-scoring behaviour as the intended GPU result → flexref
passes; or (b) have me implement CNS-style velocity reassignment and re-validate.

## Numbers for the record (STATS_PLAN §8)
Speedup 16.1× median (14.8–21.0), utilisation 100 % median, peak 21.3 GiB.
Per primary metric, margin / observed GPU difference / p_bias(adj) / p_tost:
fr_score_median 7.09 / −10.06 / 1.8e-4 / 0.98 (fails bias and equivalence);
fr_paired_dscore_median 6.01 / −10.66 / 1.8e-4 / 1.00 (fails bias and
equivalence); fr_lrmsd_median 1.37 / −0.65 / 0.058 / 0.015 (passes);
fr_paired_lrmsd_median gpu 13.25 vs cpu 15.43 Å, p_disp 1.00 (passes, noise-
alarmed). Sensitivity: this design reliably catches a ≥1σ bias and a ≥2× noise
increase; the observed score bias is ~2.2σ.

## For human review
The scientific code a scientist must check before this port is trusted is in
`REVIEW_LIST.md` (energy terms, AIR, CDIH/ssdihed, BSA/desolvation, the torsion
tree incl. the empirical proline/disulfide rules, the TAD mass matrix and RKN4
integrator, the ZXCGR EM, the schedule, the REMARK writer), with how each was
parity-tested against CNS. Beyond that list, the two findings this verdict
turns on:
1. **The ~10 kcal/mol systematic score improvement** decomposed above — is it
   acceptable, and is the Maxwell-at-bath-vs-high-T-reassign hypothesis the
   real cause? (Gate-3 failure.)
2. **Velocity initialisation**: the GPU draws Maxwell at the bath temperature,
   not CNS's high-T Cartesian reassignment. This is the suspected cause of (1)
   and the one deliberate deviation from CNS's dynamics protocol.
