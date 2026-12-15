# Where the CPU time actually goes, and what to accelerate first

Human-owned and frozen. Evidence: all 672 runs in
`/projects/amp/bucar/MOA/more_sampling_runs/{work,work_all_passive}`, parsed
from each run's `haddock_run/log` by `analysis/stage_timing.py`. Raw output:
`analysis/out/stage_summary.csv`, `analysis/out/per_run_stage_seconds.csv`,
`analysis/out/per_run_size_vs_time.csv`.

## Measured per-stage cost (336 runs per set, medians)

| Stage | median | p95 | share of wall time | CNS jobs | core-s per model |
|---|---|---|---|---|---|
| **flexref** | 10.0 h | 20.0 h | **76.0%** | 400 | ~905 |
| **rigidbody** | 2.9 h | 5.9 h | **22.1%** | 10,000 | ~10 |
| emref | 14 min | 27 min | 1.75% | 400 | ~21 |
| ilrmsdmatrix | 52 s | 88 s | 0.10% | — | — |
| topoaa | 8 s | 18 s | 0.02% | 2 | ~39 |
| caprieval ×2 | 8 s each | 15 s | 0.04% | — | — |
| seletop ×3, clustrmsd, seletopclusts | < 4 s each | | < 0.01% | — | — |

Whole run: median 13.2 h, mean 15.7 h, max 32.3 h (`results`); the
`results_all_passive` set agrees within 1 percentage point on every stage, so
this split is a property of the method, not of one restraint definition.

## Facts that shape the port

- **The CPUs were busy.** Median 964% of 10 cores across all 336 runs
  (min 925%, max 981%). This is compute, not I/O or scheduling — so it is
  addressable by a GPU rather than by better parallelism.
- **Cost tracks restraint count, then receptor size.** Spearman ρ against the
  number of receptor AIR selections: rigidbody 0.90, flexref 0.90, emref 0.84;
  against receptor atoms 0.69–0.72. sltY (6,135 atoms) needs ~16 h of flexref
  against ~8 h for ompC (3,415). The hot loop is therefore the **nonbonded and
  restraint energy/force evaluation**, not topology or setup.
- **Two different shapes of problem.** flexref is 400 long MD/annealing
  trajectories of ~4,500 atoms (deep, sequential, few systems); rigidbody is
  10,000 short rigid-body minimisations (shallow, massively parallel, tiny
  per-job). They need different GPU strategies, which is why they are separate
  stages rather than one "port CNS" task.
- **emref shares flexref's kernel.** It is the same energy terms with fewer
  steps, so it is cheap to finish once flexref works — worth doing for
  consistency even though it is only 1.75% of the time.

## Priority list

### 1. flexref — 76% of wall time *(start here)*
Batch the nonbonded + AIR energy/force evaluation across the 400 trajectories
on one GPU: all 400 models share one receptor topology and one restraint table,
so the per-step work is a batched neighbour-list/force problem, not 400
independent small ones. Ceiling if the kernel is fully hidden: ~4× on total
runtime (13.2 h → ~3.5 h). Highest payoff, hardest work; attempt it while the
try budget is untouched.

### 2. rigidbody — 22% of wall time
10,000 jobs × ~10 core-s is throughput-bound, and each job is small enough that
process startup is a real fraction of it. Two options, in order of ambition:
batch many rigid-body minimisations per GPU launch (large win), or keep CNS and
only offload the scoring/energy evaluation (smaller, safer win). After
flexref: 3.5 h → ~1.0 h.

### 3. emref — 1.75%
Reuse the flexref kernel. Small direct gain; its value is proving the kernel
generalises before the end-to-end run.

### 4. integration — end-to-end
The workflow from the original seletop models onward (flexref → emref →
clustering → caprieval) on the 16 validation pairs with every accepted GPU stage
enabled, gated against a CPU re-run of the same span. A complete GPU pipeline,
GPU rigidbody included, is also run and compared with the published results,
report only (`STATS_PLAN.md` §3 explains why it cannot be gated).

### Explicitly out of scope
`ilrmsdmatrix`, `clustrmsd`, `caprieval`, `seletop`, `topoaa` — together under
0.2% of wall time. Even a perfect port saves under two minutes per run. The
agent must not spend tries here; if a stage finishes early, the remaining
budget goes to the next stage on this list, not to these.

## Expected end state

| | now | all four stages accepted |
|---|---|---|
| median run | 13.2 h | ~2.5–3.5 h |
| 336-pair campaign on 14 concurrent slots | ~2 weeks | ~3–4 days |

These are ceilings from Amdahl's law on the measured shares, not promises. A
stage that reaches Gate 2's 5× module speedup but fails Gate 3's statistics is
not accepted, and the campaign reports the honest smaller number.
