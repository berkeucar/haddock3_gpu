# rigidbody GPU port — verdict: FAIL (Gate 3)

Written by an AI agent; not yet reviewed by a human. Branch `gpu-dev`
(`3105ef38`). GPU path behind rigidbody parameter `gpu` (default false).
Validation run: `runs/rigidbody/validation_001_20261215-212912` (Slurm
9978226, RTX 6000 Ada, 16/16 held-out pairs ok). Verdict produced by the
frozen `analysis/evaluate.py` (stats exit 1 = FAIL); I did not compute it by
hand and changed no threshold.

## Gate 1 — parity: PASS
240 models, 2 dev pairs. Every term (vdw, elec, air, desolv, bsa, score)
100 % within tolerance, Pearson r = 1.000 (`parity.md`).

## Gate 2 — performance: PASS
16 validation pairs, each the rigidbody module of a full topoaa+rigidbody run,
GPU utilisation sampled at 1 Hz over the module's own log window (`perf.md`):
- median speedup **51.5×** (range 41.6–72.0; CPU = original 10-core stage time)
- median GPU utilisation **98 %** (min 95 %)
- peak memory **15.6 GiB** (< 23 GiB; fits an RTX 3090)

## Gate 3 — statistics: FAIL
16 pairs, three arms (STATS_PLAN §3): `cpu_orig` = original seed set A (models
1–5,000), `cpu_reseed` = original seed set B (5,001–10,000), `gpu` = GPU seed
set B. Margin = 1.5 × SD(cpu_reseed − cpu_orig) per metric, no floor/cap
(`stats.md`). Primary metrics in bold.

| primary metric | p_bias(adj) | TOST | p_disp(adj) | disp ratio | margin | PASS |
|---|---|---|---|---|---|---|
| **rb_score_q05** | 1.00 | 8e-6 | 1.00 | 0.28 | 0.72 | yes |
| **rb_top4pct_score_median** | 0.89 | 7e-7 | 1.00 | 0.28 | 0.89 | yes |
| **rb_top4pct_lrmsd_median** | 1.00 | 5e-4 | **0.032** | **1.46** | 3.32 Å | **no** |

Two primary metrics pass all tests. The third, the median L-RMSD of the
top-4%-by-score models, passes the bias (Wilcoxon) and equivalence (TOST)
tests — its mean GPU−cpu_orig difference is +0.06 Å, well inside the 3.32 Å
margin — but **fails the dispersion test**: the GPU differs from `cpu_orig`
with 1.46× the pair-to-pair spread that a CPU reseed does (SD 3.24 vs 2.22 Å),
and the Wilcoxon dispersion test rejects "no difference" at Holm-adjusted
p = 0.032. The approved plan gates on that test (STATS_PLAN §4), so the stage
fails.

### Where the dispersion comes from (diagnostic, not a gate)
13 of 16 pairs: GPU−cpu_orig tracks reseed−cpu_orig within ~1 Å. Two pairs
dominate: **PeNi2_m89_vs_surA** (GPU −5.9 Å vs reseed +1.6) and
**WiCa1_vs_malE_ATCC_25922** (GPU +5.4 Å vs reseed −1.7). In both, the top-4%
L-RMSD is 41–62 Å — all of these are non-native decoys, a regime where the
HADDOCK score barely correlates with L-RMSD, so the top-4%-*by-score* set is
close to a random structural sample and small scoring differences reshuffle
which models it contains, moving its median L-RMSD by several Å. The other two
primary metrics (both score-based) are unaffected.

### Why it is a FAIL and not fixable within the rules
- The GPU uses CNS's RNG generator and seed (`iniseed + model`) but not CNS's
  *stream position*: CNS draws ~48,000 numbers inside `parameter nbonds`
  before `separate.cns` (measured; the count is not even constant and the cause
  is not established — the CNS source is unavailable). So the GPU seed-set-B
  initial poses are a *different* draw from the same distribution, not CNS's
  seed-set-B poses. The `gpu − cpu_orig` comparison is therefore unmatched,
  the same variance class as the `cpu_reseed − cpu_orig` margin — exactly what
  STATS_PLAN §3 assumes for "seeds matched *wherever the port is
  deterministic*". It is correctly measured; it simply came out 1.46×.
- The plan's own power simulation (STATS_PLAN §4) expects a 1.5× noise ratio to
  fail this gate ~30 % of the time at n = 16. This may be such a case, or a
  real excess dispersion in an uninformative metric — n = 16 cannot separate
  them, and the gate does not try to.
- The only lever that would reduce it is reproducing CNS's exact initial poses,
  which needs CNS's internal draw count (unknown, likely infeasible without
  source). The effect appears only on the held-out panel; the dev pairs show
  every term within noise (try 8). So there is nothing I can tune without
  tuning on the validation panel, which is forbidden. I did not re-run the
  identical code to seek a pass (that would be p-hacking; STATS_PLAN §7.2).

## Numbers for the record (STATS_PLAN §8)
Speedup 51.5× median, utilisation 98 % median, peak 15.6 GiB. Per primary
metric, margin / observed GPU difference / p_bias / p_tost: score_q05
0.72 / +0.02 / 1.00 / 8e-6; top4pct_score_median 0.89 / −0.13 / 0.89 / 7e-7;
top4pct_lrmsd_median 3.32 Å / +0.06 Å / 1.00 / 5e-4 (dispersion ratio 1.46,
p_disp 0.032 — the failing test). Sensitivity: this design reliably catches a
≥1σ bias and a ≥2× noise increase, not a 0.5σ bias or a 1.5× noise increase.

## For human review
The scientific code a scientist must check before this port is trusted is
listed in `REVIEW_LIST.md` (energy terms, INHIbit capped-pair force, AIR,
BSA/desolvation, HADDOCK score, the ZXCGR minimiser and the protocol), with how
each was parity-tested against the CNS binary. Two CNS behaviours this stage
depended on were established only by probing the binary and should be confirmed
against CNS internals or documentation:
1. **INHIbit capped pairs carry a force** `dE/dr2(capped) × 2·displacement`
   although their energy is locally constant (`energy_ref.nonbonded_grad`,
   kernels). Measured, not derived; it decides whether clashing rotate-180
   poses survive. cnscheck/cmp_grad.py.
2. **ZXCGR converges at** `sum(g²) ≤ 3·NMOL·tole²` with NMOL = number of
   molecules (2), not the number of minimised groups (`protocol_gpu.PhaseTable`,
   `protocol_ref`). cnscheck/t_rigmin.py.
And the key limitation: the GPU does not reproduce CNS's random-number stream
position, so per-model poses differ from CNS (same distribution). This is the
direct cause of the Gate-3 dispersion failure above.
