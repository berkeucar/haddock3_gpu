# Checks of the GPU rigid-body protocol against the CNS binary

Written by an AI agent; not yet reviewed by a human. Diagnostics, not gates.
They ran on hpce705 from `gpu_agent/runs/rigidbody/dev/{cnstrace,engine}`
(paths inside the scripts point there; outputs are not committed). CNS is the
unmodified reference install (`parity.CNS_EXE`, `parity.TOPPAR`); "probes" add
only `write coordinates`, `coor @@` read-backs or `show`/`display` statements
to a private copy of the module folder. DEV pair PeNi4_vs_ompC_ATCC_25922.

| question | script | result (2026-12-15) |
|---|---|---|
| CNS force on INHIbit-capped pairs | `rotation180_gradprobe.cns` (dumps the pose after the 180-degree flip of model 5006, prints CNS's per-atom gradient and a finite difference), `cmp_grad.py` | CNS gradient = dE/dr2 at the capped distance x the ACTUAL displacement (max rel. diff 2.6e-3, PDB rounding); zero force (old engine) is 73 % off. CNS's ligand gradient is 13x its own finite difference there. |
| ZXCGR threshold, AIR-only rigmin phases | `dump_init.py` (CNS initial pose), `t_rigmin.py` | acc = 3 * NMOL * tole^2 (NMOL = 2): 38/40 models identical to CNS for all ten minimisations (ier and call count; energies to CNS's printed 3 decimals); old 3 * ngroups: 2/40. |
| full-energy phases from identical starts | `dump_phases_rb.py` (CNS writes + reads back its pose before each of the five full minimisations), `t_rb.py` | energy traces equal CNS's for 40-160 calls in the long phases, to the end in the short ones; rot180 clash cases end with CNS's failed line search at CNS's call. |
| termination statistics | `run_cns_verbose.py` -> `cns_PeNi4.txt` (40 models, nprint 1), `t_cns_ier.py` (GPU protocol code on CPU, fp64) | per-slot ier / call-count distributions vs CNS. |
| torch path and Triton kernel vs reference with capped pairs | `t_cpu_clash.py`, `t_triton.py` (TRITON_INTERPRET) | forces/torques = energy_ref to 1e-14; Triton = torch to 5e-16. |

Known difference: initial placements use CNS's generator and seed but not its
stream position (CNS draws ~48,000 numbers inside `parameter nbonds` before
separate.cns, count not constant); per-model poses therefore differ from CNS
from the start, the distributions do not.
