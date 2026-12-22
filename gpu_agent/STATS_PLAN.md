# Statistical acceptance plan — GPU acceleration of HADDOCK3

**Status: approved by the user on 2026-12-14 (16 pairs, K = 1.5, Holm; margins set by measured noise, no floors or caps on them; deterministic metrics gated on tolerance only, §4).**
Human-owned and frozen. The agent may read and run it, never edit it.
`analysis/evaluate.py` is the executable form of this document; if the two ever
disagree, this document is what was approved and the code is wrong.

## 1. What is being claimed

A GPU stage is accepted only if it is **both** faster **and** statistically
indistinguishable from the CPU code it replaces. "Indistinguishable" is not
"a test failed to reach p < 0.05" — a port too noisy to measure would pass that.
Each primary level metric with CPU seed noise must clear both tests below.
Section 4 gives the rules for distance metrics and deterministic metrics.

1. **No detectable bias** — Wilcoxon signed-rank on the paired differences,
   p >= 0.05 (Holm-adjusted across primary metrics).
2. **Positive equivalence (TOST)** — two one-sided t-tests must *reject*
   non-equivalence at p < 0.05 against the margin in §4.

Test 1 alone can pass through ignorance; test 2 demands evidence of sameness.
Both are required. A stage that cannot show (2) is reported as
*inconclusive, treated as FAIL*, not as success.

## 2. Reference and baseline

| Item | Value |
|---|---|
| Reference results | `/projects/amp/bucar/MOA/more_sampling_runs/results` (read-only) |
| Reference HADDOCK3 | 2026.5.0 — repo commit `3105ef38` (byte-matches the installed CNS scripts) |
| Reference config | `sampling=10000`, `seletop=400`, flexref MD 2000/2000/4000/4000, `ssdihed=alphabeta`, `npart=2`, `ncores=10` |
| Baseline hardware | 10 CPU cores per run, ~96% saturated |

**The GPU branch must be cut from `3105ef38`, not from `main` (2026.12.0).**
Between the two, `rigidbody.cns` changed how `$etot` is summed and gained an
explicit `set seed`. Branching from `main` would measure a version change and a
GPU port at once, and neither could be attributed.

## 3. Three arms, and why the second one exists

For each validation pair, each stage is evaluated with three arms:

| Arm | What it is |
|---|---|
| `cpu_orig` | the published 2026.5.0 result for that pair (already computed) |
| `cpu_reseed` | same code, same inputs, **different `iniseed`** |
| `gpu` | the GPU implementation, seeds matched to `cpu_orig` wherever the port is deterministic |

`cpu_reseed` measures how much HADDOCK disagrees with *itself* across seeds.
That dispersion, not an invented tolerance, sets the equivalence margin. A GPU
port is accepted when it differs from `cpu_orig` no more than a CPU re-run does.

`cpu_reseed` must be produced by the **unmodified** reference code on CPU
(`BASELINE_HOST`, hpce705), once, in `stage0_baseline`, and reused by every later
stage. It is never regenerated to help a failing stage pass.

### How each `cpu_reseed` arm is made (the recipe is part of the design)

Every validation pair's original run kept all of its steps (topoaa through
caprieval; paths in `panels/pair_index.csv`), so **nothing before flexref is
re-run**.

Seeds in this workflow are `iniseed + model number` in rigidbody (`iniseed` =
917; verified unique and in that pattern for all 18 panel runs), and
flexref/emref **inherit each input model's seed** (`seed=model.seed`).

| Arm for | How it is made | CPU cost |
|---|---|---|
| rigidbody | **No re-run.** Each of the 10,000 rigidbody models was its own CNS job with its own seed, so one stored run already holds two independent runs: seed set A (models 1–5,000) and seed set B (5,001–10,000). `cpu_orig` = original set A, `cpu_reseed` = original set B, `gpu` = the GPU run's set B (same seeds as the CPU's set B). Metrics use the best 4% of each set (200 of 5,000), the same tail as the 400 of 10,000 seletop keeps. The GPU module must therefore keep CNS numbering and seeds (`iniseed + model number`). | 0 |
| flexref and integration | **One run per pair, starting from the original `02_seletop`** (all 400 models), every model's seed **+20,000**, then flexref → seletop → emref → … → caprieval exactly as in `docking.cfg`, unmodified 2026.5.0. Its `03_flexref` is the flexref arm; its final tables are the integration arm. | ~2,050 core-h |
| emref | From the original `03_flexref` models, seeds +20,000, emref only (so it pairs with the original emref model by model). | ~40 core-h |

The +20,000 offset keeps every re-run seed outside the original range
(918–10,917), so no re-run model reuses the random stream of any original model.

The GPU arms start from the same places: GPU flexref from the original 400
seletop models with their original seeds; GPU emref from the original flexref
models; the GPU integration run from the original seletop. Pair-level metrics
use the starts common to all three arms.

**Consequence for integration.** Because the CPU noise arm starts at seletop,
the integration gate measures flexref onward. GPU rigidbody is judged at its own
stage, at the interface that matters downstream: the distribution of the 400
models handed to flexref. A complete GPU pipeline (GPU rigidbody included) is
also run on the 16 pairs and compared with `cpu_orig`, **report only, not
gated** — there is no CPU noise arm for the full chain to gate it against.

**Machine.** The original runs were made on a Xeon Gold 6150 machine; the
`cpu_reseed` runs are made on `hpce705` (Xeon E7-8867 v3). So
`cpu_reseed − cpu_orig` measures seed noise plus any machine-to-machine
difference. That is the right yardstick for a GPU port, which changes the
machine too. A platform check (one dev pair's emref re-run with the original
seeds, `AGENT_BRIEF.md` §1a) shows whether the machine part is zero. It matters
most for metrics that would otherwise come out deterministic: a small machine
difference makes such a metric look stochastic with a very small SD, and its
margin small with it. The agent reports this with the noise table.

Total CPU: ~2,100 core-h as measured on the original machine, run on `hpce705`
under a 60-core cap (6 runs at once). hpce705's older cores are probably ~20%
slower, so expect about 2 days of wall time; longest single job ~24–30 h, under the 72 h limit.
The rigidbody stage needs none of it and can start immediately.

### Why rigidbody uses the stored seed sets, not resampling

Resampling the stored models (bootstrap) was the first idea. Checked on real
data (`analysis/validate_rb_bootstrap.py`, output in
`analysis/out/rb_bootstrap_check.txt`, all 18 panel pairs): it matched real
seed-to-seed noise for the score metrics (RMS z = 1.19 and 1.25, expected
0.68–1.32) but **overstated it ~1.75× for the L-RMSD metric** (RMS z = 0.57),
which would have made that gate too lenient. The two seed sets need no such
assumption: every arm is a real run of equal size, and a GPU that reproduced
CNS exactly would equal `cpu_reseed` exactly. Cost: each arm is 5,000 models
instead of 10,000, so absolute run-to-run noise is about √2 larger than for a
full run; the operating characteristics in §4, which are in units of that
noise, are unchanged.

Measured on the 16 validation pairs (seed set B − seed set A):

| metric | typical value | SD(D_cpu) | margin = 1.5 × SD |
|---|---|---|---|
| **rb_score_q05** | −13.75 | 0.48 | 0.72 |
| **rb_top4pct_score_median** | −16.76 | 0.59 | 0.89 |
| **rb_top4pct_lrmsd_median** | 25.8 Å | 2.22 | 3.32 Å |
| rb_score_q01 | −19.19 | 0.85 | 1.28 |
| rb_top4pct_air_median | 561 | 40.6 | 60.9 |

Run through `evaluate.py` with these data: a GPU identical to CNS → PASS; a GPU
whose top-4% median score is 0.5 better on every pair → FAIL; the same data with
a deliberately broken baseline (CPU L-RMSD noise ×4) → REVIEW.

## 4. Design, as approved

- **Validation panel: the 16 pairs in `panels/validation_pairs.txt`** — two per
  target (8 targets), split at the median peptide size, drawn once with seed
  20261214 and then frozen. They cover 3,415–6,136 receptor atoms and 127–334
  peptide atoms, i.e. the full observed cost range.
- **Equivalence margin for level metrics with CPU seed noise.** Use
  `margin = 1.5 × SD(cpu_reseed - cpu_orig)` with the sample standard deviation
  across the 16 pairs (K = 1.5). Apply no floor or cap to this margin
  (user decision, 2026-12-14).
  The two fixed values per metric family serve separate purposes.

  | family | deterministic tolerance | noise alarm |
  |---|---|---|
  | score (kcal/mol) | 1.0 | 10.0 |
  | L-RMSD (Å) | 0.25 | 5.0 |
  | fractions | 0.02 | 0.20 |
  | AIR energy | 2.0 | 150.0 |
  | counts | 0.5 | 3.0 |

  *Deterministic tolerance* is used only when the CPU re-run reproduces
  `cpu_orig` exactly on every pair, so there is no noise to measure (see below).

  **Noise alarms.** For each non-deterministic primary metric, compare the
  following quantity with its family's alarm threshold.

  - **Level metrics** use the equivalence margin above. This includes
    L-RMSD measured against a fixed reference.
  - **Distance metrics** use the median of the 16 CPU re-run distances from
    `cpu_orig` (`median_cpu`). This applies to `fr_paired_lrmsd_median`,
    `em_paired_lrmsd_median` and `best_lrmsd_to_orig`. The alarm triggers
    only when the median **exceeds 5.0 Å**. The JSON and Markdown reports
    also show `cpu_distance_k_sd_report_only`, calculated as 1.5 × the sample
    standard deviation of those same per-pair distances (divisor 15). This
    diagnostic describes variation across pairs. It has no effect on the
    alarm, the pairwise test, the deterministic tolerance or the verdict.

  An alarm can indicate incorrect inputs or genuine CPU variability. For
  context, the largest rigidbody values of 1.5 × SD in the original baseline
  were 3.3 Å for L-RMSD and 60.9 for AIR energy.

  An alarm changes an otherwise passing stage to **REVIEW** for the operator.
  A failing stage remains **FAIL**. An alarm never changes a margin or a
  tolerance. A stage under review stays blocked pending the operator's
  decision in `state/DECISIONS.md`.

- **Multiplicity: Holm adjustment** across the primary metrics of a stage,
  applied to the two "no difference" tests (bias, dispersion). TOST is *not*
  adjusted: Holm on an equivalence test would make the gate easier to pass.
- **Dev/validation split.** The 2 pairs in `panels/dev_pairs.txt` are for
  debugging. The 16 validation pairs are **held out**: `bin/submit_job.sh`
  refuses any `try` job that references one. Tuning on the panel you later test
  on would invalidate every number below.

### Operating characteristics (measured, not assumed)

500 Monte Carlo simulations of these exact tests, 3 primary level metrics,
n = 16, K = 1.5, Holm (`analysis/simulate_power.py`, output in
`analysis/out/power_simulation.txt`):

| Truth about the GPU port | P(stage PASSes) |
|---|---|
| correct (behaves like a CPU re-run) | **0.89** |
| bias 0.5σ | 0.57 |
| bias 1.0σ | 0.06 |
| bias 1.5σ | 0.00 |
| noise ×1.5 | 0.70 |
| noise ×2 | 0.37 |

Read honestly: this design reliably catches a bias of about one reseed SD or
more (~3–12 kcal/mol on top-cluster score, depending on the pair), and
reliably catches a port twice as noisy as CPU. **It does not reliably catch a
0.5σ bias or a 1.5× noise increase.** Detecting those needs several times 16
pairs, which the GPU budget does not allow. A PASS here means "no bias of
practical size was detectable at this sample size", not "provably identical".

A hard cap on the dispersion ratio was **removed** after simulation showed it
failed a genuinely correct port ~45% of the time at n = 16. The ratio is still
computed and reported; only the Wilcoxon dispersion test gates.

### Stages with no seed noise (likely emref) — approved: tolerance only

emref is Powell minimisation with no dynamics. Its only seed-dependent element
is which half of the AIRs `npart = 2` drops. If the CPU re-run reproduces
`cpu_orig` **exactly** for a metric, then "no significant difference" can only
mean "bit-identical", which no reimplementation on different hardware and
floating point can meet. For such a metric (detected automatically as
`|cpu_reseed - cpu_orig| < 1e-9` on every pair, and flagged `deterministic`
in the report):

- the gate is **TOST within the deterministic tolerance** (score ±1.0, L-RMSD ±0.25 Å);
- the bias and dispersion tests are computed and reported but **do not gate**;
- distance metrics must not significantly exceed the tolerance (0.25 Å L-RMSD
  between the GPU and CPU model grown from the same start).

In effect a deterministic stage is judged by numerical agreement, not by seed
statistics. Requiring the Wilcoxon tests there too would make any consistent
float-level offset fail the stage; the user considered that alternative and
chose tolerance only (2026-12-14).

For distance metrics otherwise, the GPU's distance from `cpu_orig` is compared
with the CPU re-run's own distance, pair by pair, with no floor.

## 5. Metrics

Extracted by `analysis/collect_metrics.py` (frozen) from REMARK records and
`io.json`, identically for all three arms. Receptor = chain A, peptide = chain B.
L-RMSD = peptide CA RMSD after superposing receptor CA atoms.

**rigidbody** (primary in bold)
Computed per seed set (5,000 models; "top 4%" = 200, the same tail as the
400 of 10,000 that seletop passes on):
- **`rb_score_q05`** — 5th percentile HADDOCK score
- **`rb_top4pct_score_median`** — median score of the top 4%
- **`rb_top4pct_lrmsd_median`** — median L-RMSD of the top 4% to the published best model
- secondary: `rb_score_q01`, `rb_score_median`, `rb_top4pct_air_median`,
  `rb_top4pct_lrmsd_q05`, `rb_top4pct_frac_lrmsd5`; the GPU run's seed set A is
  also reported against `cpu_orig` (not gated)

**flexref**
- **`fr_score_median`**, **`fr_lrmsd_median`**
- **`fr_paired_dscore_median`** — median score difference for models grown from
  the *same* rigidbody start (the sharpest test available, since flexref records
  its starting structure)
- **`fr_paired_lrmsd_median`** — median L-RMSD between the GPU and CPU model from
  the same start; a *distance*, so it is tested for being no larger than the
  CPU-vs-CPU distance, not for equivalence to zero
- secondary: `fr_score_q05`, `fr_air_median`, `fr_lrmsd_q05`, `fr_frac_lrmsd5`

**emref** — the same set with the `em_` prefix.

**integration** (end-to-end run) — **`top_cluster_score`**,
**`best_model_score`**, **`best_lrmsd_to_orig`**; secondary
`top_cluster_size`, `n_clusters`.

Pair-level metrics for flexref/emref are computed on the **intersection of
starting structures present in all three arms**, so no arm is credited for
models the others never saw.

## 6. Gates, in order. A stage must clear all three.

**Gate 1 — numerical parity** (cheap, runs on the 2 dev pairs, before any
statistics). GPU energies vs CNS energies for the same input coordinates:
- >= 95% of models within `max(0.5 kcal/mol, 1% of |CNS value|)`; BSA tolerance 5 Å²
- Pearson r >= 0.999 per term
- >= 200 models, >= 2 pairs
- terms: bonds, angles, improper, dihe, vdw, elec, air, desolv, bsa, score
  (rigidbody: vdw, elec, air, desolv, bsa, score)

A port that fails parity is wrong, and no amount of downstream statistics
rescues it. Parity on held-out pairs is refused.

**Gate 2 — performance** (on the 16 validation runs):
- median GPU utilisation during the module >= 70%
- median speedup >= 5× vs the same pair's original 10-core CPU stage time
- peak GPU memory per device <= 23,000 MiB, except for the new
  `flexref_v2` revision approved in Phase 1B-E. Its limit is 48 GB
  (48,000,000,000 bytes, at most 45,776 whole MiB in the sampled data).
  Apply it to the largest observed value across all pairs. Keep historical
  reports and all other stages under the original rule.

Utilisation is sampled at 1 Hz by `nvidia-smi` for the *module's own* time
window, taken from the HADDOCK log — not the whole job, which would be diluted
by topology and I/O.

**Gate 3 — statistics**: §1 and §4, on all 16 validation pairs, all primary
metrics. Incomplete arms fail; `evaluate.py` will not drop a pair to reach a
verdict.

## 7. Rules that keep this honest

1. The agent runs `evaluate.py`; it never computes a verdict by hand, and never
   edits it, `collect_metrics.py`, anything in `panels/` (`dev_pairs.txt`,
   `validation_pairs.txt`, `pair_index.csv`) or this file. Changes are blocked
   by `hooks/guard.py` and by the approved-hash manifest in
   `state/approvals.json`; if a frozen file changes, the campaign halts and the
   user is emailed.
2. **One verdict per stage.** The gate is run on the complete validation set
   once. Re-running statistics after a tweak, or on a subset, is p-hacking; if a
   stage is revised, every validation run is redone (and the validation budget,
   `MAX_VALIDATIONS = 3`, limits how often that can happen). Phase 1B-E
   grants `flexref_v2` 12 separate development tries. The original
   flexref validation counts toward the shared three and its verdict stands.
   The revision needs fresh parity evidence on both development pairs,
   all terms for the same models, and one new complete validation set.
3. A FAIL is reported as a FAIL. The agent emails the user and moves to the
   next stage; it does not relax a threshold, swap a metric, or re-define the
   margin.
4. Every verdict is committed: `<stage>/{parity,perf,stats}.{json,md}` plus the
   inputs they were computed from.
5. Seeds, partitions, node names, GPU model, driver and commit SHA are recorded
   with every run, so any number here can be traced back to the job that made it.

## 8. What the user is asked to confirm at the end

For each accepted stage the final email states: speedup, GPU utilisation, the
margin actually used per metric, the observed difference, both p-values, and
the honest sensitivity limit from §4. Acceptance of the *campaign* remains the
user's decision; the agent's PASS is evidence, not permission.
