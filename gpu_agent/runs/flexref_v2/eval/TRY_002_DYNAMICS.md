# Try 2 completed with a neighbor-list alarm

**Hold for human review.** Both development pairs completed the full GPU
flexref protocol. In both batches, atoms moved farther between neighbor-list
builds than the bound that guarantees coverage of all interacting pairs.
The logs cannot establish whether the calculation missed any interactions.

| Development pair | Verified outputs | Module time | Median GPU use | Peak memory | Checks over 1 Å | Largest displacement |
|---|---:|---:|---:|---:|---:|---:|
| PeNi4 vs ompC | 64/64 | 482.937 s | 97% | 4,628 MiB | 5 | 2.1865 Å |
| LoGi1 vs sltY | 64/64 | 946.198 s | 99% | 8,310 MiB | 3 | 2.1905 Å |

We used the first 64 selected starts per pair to fit a single 30-minute
allocation. The runner kept the original seeds, both minimizations and
2,000 high-temperature steps followed by 2,000, 4,000 and 4,000 cooling
steps. Both logs recorded all stages. Each stage's last cycle had a
rounded mean temperature matching its bath (2,000, 500, 50 and 50 K).
The run exercised the stage-level velocity reassignment path. It did
not compare internal velocities or trajectories directly against CNS.

The GPU figures use each assigned device during that pair's module
window. The whole-job summary includes idle time. These development
measurements cannot establish Gate 2 performance or Gate 3 equivalence.
No new gate was evaluated.

## Execution evidence

Slurm job `9986646` ran on `dlhost14` in `gpuA6000short` with two RTX
A6000s and driver 580.95.05. Slurm recorded COMPLETED, exit `0:0`,
elapsed 18 min 20 s. The [runner](scripts/dev_dynamics.py) at `c697c595`
used the source tree from `ae22a209`. Both workers exited zero. Checks
covered stage lengths, output inventories, identities, seeds, finite
scores and AIR energies, alpha-carbon inventories and PDB termination.

Both runs reported warnings during optional analysis of the copied
upstream steps. Topology analysis encountered a dictionary without
`rel_path`. Rigid-body analysis requested files outside the selected
subset. Neither upstream analysis is evidence for this check.

The original logs, seeds, samples and models stay under
`runs/flexref_v2/try_002_20261221-213139/` in the live checkout.
SHA-256 digests for the local records follow.

| Record | SHA-256 |
|---|---|
| `dynamics.json` | `15c610fa991a287de1336e65b8c243a9b130f3fcae3ddd8d342e18bdf9d076b5` |
| PeNi4 `run/log` | `d9d30864fe72634b7642a690338b5b80a09cd6405c06071e4218fc9dd2dab4b2` |
| LoGi1 `run/log` | `b580979ca69b23b4d523d9646dd6271988736315cdb0238c91ddd1fc8fd58e11` |

## For human review

The AI-written [batch driver](../../../../src/haddock/modules/refinement/flexref/gpu/batch_md.py)
checks maximum displacement every four integration steps. With a 10.5 Å
list cutoff and an 8.5 Å interaction cutoff, the conservative bound is
(10.5 − 8.5) / 2 = 1.0 Å per atom. The driver requests a rebuild above
0.5 Å and counts checks above 1.0 Å. Counts are per batch check. They
do not identify affected models, stages, missing pairs or force errors.

Before any validation, review when the CPU/CNS reference at `3105ef38`
updates its list. An authorized diagnostic could compare the existing
list against a freshly built list at the same force evaluations, including
intermediate integration positions. Preserve the original validation
failure. Its score discrepancy remains unexplained.
