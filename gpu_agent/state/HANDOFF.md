# Handoff

Written 2026-12-16 ~06:53. Stage: flexref (active, tries 0/12, validations 0/3).
stage0_baseline CPU lanes still running on hpce705. rigidbody FAILED (closed;
reopen only if user writes DECISIONS.md — none yet). DECISIONS.md empty.

This session built and verified the ENTIRE flexref GPU computational core using
ZERO gpu tries (all checks ran locally on CPU — correct: tries are for real GPU
runs). Four pieces, each physics/arithmetic-verified. What remains is build-
order (c): full-length end-to-end + the CNS cross-checks, all gated on the
baseline freeing the 60 hpce705 cores (~Dec 17). DO NOT burn tries on GPU runs
before the CNS reference exists to compare against.

## stage0_baseline — baseline lanes (check EVERY session)
6 lanes on hpce705, nice, started 2026-12-14 23:52, 72h limit ⇒ deadline
2026-12-17 23:52. At 06:53 Dec 16: all 16 emref_only DONE; 12/16 flexref_end
DONE; lanes 2936700 + 2936620 COMPLETE (results recorded). 4 lanes still
running: hpce705:2936431 2936490 2936557 2936768 — each finishing its last
flexref_end pair (the 4 remaining of the handoff's "last 5":
OdMa2_vs_ompC_BAA, PeNi4_m41_vs_lamB, RaCa2_vs_ompC_ATCC, TeBi1_m2_vs_ompC_ATCC,
WiCa1_vs_malE_ATCC — one of those 5 finished this session). Check:
`python3 bin/ledger.py local-state hpce705:<pgid>` (exit 3 = running) and
`grep -h flexref_end runs/stage0_baseline/baseline_00*/lane_status.tsv | grep -c rc=0`
(want 16). WHEN ALL 16 flexref_end DONE: record each finished lane with
`ledger.py job-result hpce705:<pgid> success`, then collect the flexref noise
arm + integration arm with analysis/collect_metrics.py, then send the OWED
stage0 step-5 noise email (emref table: PROGRESS 2026-12-15 22:15; add flexref +
the platform-check PASS from try_001 + the emref-nondeterminism note). The 60
cores are FULL until these finish — DO NOT run CNS parity/probe jobs on hpce705
until then.

## flexref — what is BUILT and VERIFIED this session (all CPU, no CNS, no try)
All under src/haddock/modules/refinement/flexref/gpu/ ; checks under
runs/flexref/eval/scripts/cnstad/. Commits df6e4055, 0f95cca2, 2b80bd0b,
d458edf6.
1. em.py — Cartesian EM (CNS `minimize powell`). MDPotential = full EM force
   field (bond+angle+dihe+impr + FULL weighted nonbonded igroup intra=1/
   inter=kinter + AIR + CDIH; NOT parity.py's intermolecular-only scoring; BSA/
   desolv excluded). free_atom_mask = CNS fix selection. powell_minimize =
   Polak-Ribiere(+) CG + strong-Wolfe line search; pair list fixed within a
   line search, rebuilt each outer iter. t_em.py (dev PeNi4 m1): force=-dE/dx to
   1e-7; monotone descent; recovers a 1e5-kcal clash to the same minimum,
   grad_rms down ~3000x. PASS.
2. tad.maxwell_u + the tcoupling term already in tad.accelerations. maxwell_u
   draws u~N(0,kT M^-1) (correct equipartition). t_thermostat.py (bath 1000 K,
   fbeta 100): Maxwell draw mean T 1011 K; thermostat holds/heats/cools to the
   bath from any start. PASS. (cns_reassign NOT needed for production — redraw
   Maxwell each stage.)
3. schedule.py — build_schedule -> ordered Stages of Cycles (hightemp, cool1,
   cool2, cool3) with exact CNS ramp arithmetic (temp linear, restraint k
   geometric, asy/masy linear, kinter linear with (ncycle-1) denom; cool3
   ncycle=20; rsw/mrsw held at prev-stage value; dt=timestep*tadfactor, capped
   4 in hot/cool1 when nfle>0, =1 in cool2/3). t_schedule.py: endpoint
   invariants etc. for nfle 0 and 1 — ALL PASS.
4. md.py — run_protocol = initial EM -> hot -> cool1 -> cool2 -> cool3 -> final
   EM, driving tad.py via schedule.py with per-stage tree rebuilds and Maxwell
   velocity redraws at each stage. t_md.py smoke (REDUCED 6 steps/cycle, dev
   PeNi4 m1): trees fle 60/side 91/back 125 groups; all stages finite (max|x|
   33 A); T TRACKS the falling bath each stage; EM bookends descend. SMOKE PASS.

Also verified in prior sessions (still true): torsion trees identical to CNS
(t_tree.py); energy/force parity 1e-9 (forcefield.py+energy.py, t_energy.py);
TAD integrator energy conservation (t_integ.py).

## flexref — what is NOT verified / NOT built (the open work, build-order c)
- NO CNS cross-check of any of the above yet (cores busy). When cores free, run
  these on dev pairs (PeNi4, LoGi1 — NOT validation pairs):
  (i) EM parity: CNS `minimize powell nstep=200 drop=10` on a dev model with
      *_hot scales + flex_segment_back fix, compare final energy/structure to
      em.powell_minimize (same scales/mask). Expect close, not bit-identical
      (different minimiser path; Gate 3 is statistical). NOTE t_em.py (B) found
      the GPU EM reaches ~45 kcal BELOW the CNS *output* structure — EXPECTED
      (that structure was made at cool3 scales, not *_hot); the real check is
      min-from-same-start-same-scales vs CNS.
  (ii) cool3-end energy parity already has a harness (parity.py ref/gpu) — the
      Gate-1 FORMAL scale-up (>=200 models, >=2 pairs) is a mechanical run of
      parity.py `ref` (CNS) then `gpu`; `ref` needs the cores.
  (iii) end-to-end: run md.run_protocol at FULL step counts on a dev model, then
      compare final energies + structure distribution to that pair's cpu_reseed
      arm (Gate 3 paired metrics). This is the real validation; do it on CPU
      first for one dev model to sanity-check, then it becomes the GPU path.
- md.py uses REDUCED steps only in the smoke test; full-length run not yet done.
  At the cold end of cool2/3 with 6 steps/cycle T sat a bit above bath (coupling
  lag) — recheck it tracks at full step counts.
- ssdihed CDIH restraints NOT reconstructed (empty CDIH in em.py/md.py). CNS
  builds them from protein-ss-restraints-alpha-beta.cns (ssdihed=alphabeta).
  Needed for faithful energies; build from that script, unit-check counts/phi0.
- Model OUTPUT in CNS REMARK/io.json format NOT built (reuse rigidbody surface
  code for BSA/desolv/score; REMARK values are verifiable against
  parity.GPUTerms.terms which matches CNS). Needed before any validation submit.
- Module wiring: the GPU path must live behind a defaults.yaml parameter that
  defaults OFF (brief §2), producing the same file names/numbering/io.json as
  the CNS module. NOT started. The seletop io.json is jsonpickle — decode/
  re-encode as HADDOCK does (gear/extend_run.py), never edit py/id by hand.
- cns_reassign (tad.py) still unverified on the full system — but NOT needed for
  production (Maxwell redraw). Leave it; only for a deterministic trajectory
  check if ever wanted.

## Exact next action
1. Baseline check (above). If all 16 flexref_end DONE: do the owed stage0
   collection + step-5 email FIRST (it is owed), recording lane results.
2. flexref, once cores free: the CNS cross-checks (i)->(ii)->(iii) above, on dev
   pairs, in that order. No GPU `try` needed for the local physics / CPU
   end-to-end checks — save the 12 tries for real GPU validation runs. Only
   after a dev model runs clean end-to-end AND the CNS cross-checks pass: the
   Gate-1 formal parity scale-up, then wire the module output + param, then a
   validation submission.
3. If cores are still busy: the buildable-without-cores items are ssdihed CDIH
   and the REMARK model-output writer (verify against parity.GPUTerms.terms).

## In-flight jobs
- hpce705 baseline lanes 2936431 2936490 2936557 2936768 (above). No GPU jobs.
  No stray processes. All work committed + pushed through d458edf6.
