# emref GPU port — what a scientist must review

Written by an AI agent; not yet reviewed by a human. Everything below is in
`src/haddock/modules/refinement/emref/gpu/` (behind the emref parameter `gpu`,
default false; CNS stays the default and the reference). The emref GPU path
REUSES the flexref GPU energy/minimiser code — see
`runs/flexref/eval/REVIEW_LIST.md` for the shared force field, surface, ZXCGR
minimiser and REMARK writer. This list covers only what is NEW or DIFFERENT for
emref. Tests/probes live in `gpu_agent/runs/emref/eval/scripts/` and
`gpu_agent/runs/emref/dev/probe/`.

Review the [shared partition correction](../../flexref/eval/PARTITION_REFERENCE.md#implemented-correction)
for the current selector and reporting logic. The emref batch and scoring
paths replay the CNS mask. Both finishing paths report the effective test
partition. The checks below describe the earlier revision.

## 1. Energy terms that DIFFER from flexref (AI-POLICY: energy terms)
| item | emref value / formula | how checked |
|---|---|---|
| electrostatics (`energy.py` NBSettings `elec_mode="cdie_shift"`, `batch_pot` PyTorch path) | emref `dielec = cdie`: CONSTANT dielectric with CNS shifted truncation `qq/(eps·r)·(1−r²/roff²)²`, true r (no rmin cap), eps=1, NOT switched — differs from flexref rdie-switch | `dev/probe/elec_probe.py`: cdie-shift matched CNS emref REMARK elec −334.267 vs −334.203; rdie/plain-cdie/truncated all wrong. `dev/probe/verify_cdie.py`: batch==autograd 2.5e-10 energy, 1.6e-12 force. Gate 1 parity elec r=1.0, median_abs_err 2e-4 |
| vdw | switched (same as flexref), unchanged | Gate 1 parity vdw r=1.0 (1.98e-5) |
| AIR | emref main-noe: scale = `ambig_scale` (50), soft-square rsw 0.5, asy 0.1, mrsw 0.5, masy −0.1, ceiling 1000; npart=2 random-removal partition from the model seed | Gate 1 parity air r=1.0 (2.5e-5) |
| CDIH | NONE. ssdihed="alphabeta" but dihedrals_on=false in the campaign, so flags.cdih=false and emref.cns applies no dihedral restraints. **Verify the claim** that CDIH energy is identically 0: the energy-only parity REMARK cdih field = 0 on every dev model | `engine.check_supported` rejects dihedrals_on=true |
| REMARK "total" | HADDOCK component sum (vdw+elec+air); differs from CNS $etot by ~4 kcal. Cosmetic — not used by scoring, any gate, or parity (which tests components) | flagged; `dev/probe/total_probe.py` |

## 2. EM protocol and restraint logic (AI-POLICY: docking algorithm, restraint logic)
`gpu/protocol.py:BatchEmref`. emref has NO dynamics — three `minimize powell`
calls (emref.cns 278–318), reusing the flexref ZXCGR minimiser.
| item | behaviour | how checked / RISK |
|---|---|---|
| harmonic positional restraints | toward the INPUT coords (`do (refx=x)` once before EM1; EM2 does not reset). **Energy per atom = k·\|r−r0\|² with CNS's FULL k, not k/2** | **FLAG**: the factor is the agent's reading of CNS `restraints harmonic exponent=2`; confirm the k convention |
| EM1 / EM2 / EM3 force-constant maps | EM1 k=5 on heavy, non-water, non-ion atoms NOT in a flexible segment; EM2 k=1 on backbone {N,CA,C} non-flex; EM3 no restraint | `protocol.backbone_mask` uses CNS "#"=digits (not flexref `_match`'s "#"→"*", which would grab all carbons) |
| flexible-segment mask (`tad_topology.store5`) | nseg1=nseg2=−1 → AUTOMATIC interface flexibility (flexauto-neighbors) PLUS the fully-flexible peptide fle_seg B 1–15. store5 marks these; they get harm=0 | **RISK / least-tested**: the flexauto interface selection and the store5 "back" mode are reused from flexref but were NOT independently diffed against CNS for emref specifically. If the GPU's free/restrained partition differs from CNS, the EM1/EM2 trajectory differs |
| free atoms | all atoms free in the minimiser (no SHA, no rigid molecule in the campaign); `check_supported` + BatchEmref guards refuse SHA/water/nseg=0/nseg>0 | — |
| nemsteps | 200 steps per stage (campaign default) | — |

## 3. Parity harness (AI-POLICY: CNS parameter handling) — READ THIS
`gpu/parity.py:energy_only_cns`. **CNS `minimize powell nstep=0` does NOT do
zero steps — it minimises to CONVERGENCE** (verified from the CNS log: hundreds
of cycles, 10626 DOF). So emref.cns with nemsteps=0 fully relaxes the strained
flexref input (bonds 400→59) before writing REMARKs; it does NOT report energies
for the input coordinates, which Gate 1 requires. The harness therefore removes
the single unconditional `mini powell nstep=$nemsteps` (emref.cns line 318); the
two harmonic rounds are already guarded by `nemsteps>0`. **Verify**: the
reference emref.cns file is untouched (the removal is a text replace at
parity-generation time); refx/refy/refz hold the input and are restored at
emref.cns 346–348 so every printed term is on the input frame; the energy
function / nbonds / dielectric / AIR scales are emref.cns verbatim.

## 4. Outputs (AI-POLICY: scoring) — reused from flexref
`engine.run_emref_gpu` → `header_lines` / `write_pdb` / `_score_and_export`
(HaddockModel from REMARKs, io.json). Same file names, numbering, seeds and
REMARK block as the CNS emref jobs, so downstream modules and
`collect_metrics.py` are unchanged. Gate 1 parity: 220 models, 2 dev pairs,
all 10 terms r=1.0, frac_within_tol=1.0 (`parity.md`).

## 5. Known limitations
- GPU vs CNS trajectories cannot match model-by-model (minimiser path
  differences); judged by the Gate 3 score/metric DISTRIBUTIONS vs the CPU
  reseed noise, not per model.
- The flexauto interface selection for emref is unverified against CNS (item 2).
