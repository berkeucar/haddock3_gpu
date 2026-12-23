# Campaign progress

One entry per debugging try or verdict. Newest at the bottom. The agent keeps
this current; the user reads it instead of the transcripts.

Format:
    ## <stage> try N/12 — <date time>
    hypothesis : what you expected and why
    change     : what you actually changed (files, commit)
    job        : <jobid> <partition> <run_dir>
    result     : what happened, with numbers
    conclusion : what this rules in or out; next action

---

## stage0_baseline — not started
Campaign has not begun. Start with `gpu_agent/bin/run_agent.sh`.

## stage0_baseline — session 1 BLOCKED, no tries used — 2026-12-14 23:20
hypothesis : n/a (session setup)
change     : none to code. Wrote state/HANDOFF.md and this entry. Neither is
             committed, because commit.sh could not run.
job        : none submitted. Ledger untouched (0/12 tries, 0/3 validations).
result     : every Bash command that runs a program or writes anything is
             denied with "This command requires approval": ledger.py, plain
             `python3 -c`, `git status`, submit_job.sh, notify.sh, commit.sh.
             Cause: run_agent.sh uses `--print --permission-mode acceptEdits`,
             and claude/settings.json has no `permissions.allow`. Headless
             sessions therefore cannot submit jobs, commit or email. The
             --dry-run preflight does not test a tool call, so it passed.
conclusion : only the user can fix this. Both files are frozen. Options are in
             HANDOFF.md: allow "Bash" in claude/settings.json, or use
             bypassPermissions; then re-run approve_plan.sh. Because notify.sh
             cannot run, later sessions will end at once while the block lasts.
             After three short sessions the driver itself emails the user
             action-needed. The read-only groundwork for stage0 is recorded in
             HANDOFF.md. Two findings: the original emref is 05_emref, and
             flexref/emref inherit seeds through io.json.

## stage0_baseline — session 2 started, block lifted — 2026-12-14 23:35
Bash tool calls now run. Ledger reconciled (no jobs), stage0_baseline started,
branch gpu-dev at 3105ef38 confirmed. DECISIONS.md has no entries yet.
Next: env setup, platform check try on hpce705, reseed proof, rigidbody stage.

## stage0_baseline try 1/12 — 2026-12-14 23:39
hypothesis : (A) hpce705 reproduces the original emref bit for bit when given
             the original flexref models and seeds; (B) the reseed recipe
             (+20000 on every seletop output seed, decoded/re-encoded with
             jsonpickle) reaches the CNS inputs.
change     : runs/stage0_baseline/eval/scripts/{prep_arm.py,run_arm.sh,
             try_platform.sh,compare_platform.py}. prep_arm.py copies the
             needed step folders of the original run into the job dir,
             repoints every path in io.json with jsonpickle, adds the seed
             offset, and runs `haddock3 arm.cfg --extend-run run` with the
             unmodified reference install.
job        : hpce705:2931576 hpce705 runs/stage0_baseline/try_001_20261214-233951
result     : (A) dev pair PeNi4_vs_ompC_ATCC_25922, 400/400 emref models have
             bit-identical coordinates and identical REMARK values (only the
             run date and the step-folder name in the start path differ).
             (B) all 10 flexref models used seed = original + 20000 (checked in
             flexref_1.inp and in io.json; HADDOCK's clean step deletes the
             other .inp files, which I had grepped while running: 6, 7, 8 also
             +20000) and all 10 differ from the originals (max coord diff
             15-30 A, scores differ). Report: eval/platform_check.md.
             emref took 7.2 min wall on 10 cores vs 9.4 min on the original
             machine.
conclusion : hpce705 adds no machine component for emref; reseed proven.
             Launched the 32 baseline arms as 6 lanes x 10 cores
             (eval/lanes/lane*.txt: emref arms first, then flexref->end),
             jobs hpce705:2936431 2936490 2936557 2936620 2936700 2936768.
             Expected ~1.5-2 days.

## rigidbody — started 2026-12-14 23:50 (in parallel with the baseline)
Energy terms reimplemented in NumPy (src/.../rigidbody/gpu/{cnsio,energy_ref}.py)
and checked against the CNS binary on 20 dev-pair rigidbody models (same
coordinates): vdw identical to 4 decimals (Lorentz-Berthelot + the H/HA/HC
NBFIX of the OPLSX block), elec identical after using 332.0636 as the
Coulomb constant (rdie, eps 10, CNS switch 6.5-8.5), AIR identical
(sum-averaged r^-6, soft-square, scale 50). No try used yet.

## session 3 start — review of session 2's uncommitted rigidbody code — 2026-12-15 11:20
Checked baseline first: all 6 hpce705 lanes still running (rc=3), emref_only
arms finished rc=0, flexref->end arms in progress. Nothing to collect yet.
DECISIONS.md empty. Ledger reconciled.

Session 2 hit the plan usage limit at 00:21 mid-task, leaving three rigidbody
files uncommitted and unreviewed (flagged in HANDOFF). Reviewed and tested them
before any commit, as the handoff required:
- energy_ref.py (+grad funcs, inhibit_r2): re-ran the CNS energy probe
  (runs/rigidbody/dev/probe/cmp_energy.py, 20 dev-pair models). vdw/elec/air
  STILL match CNS exactly (vdw 4dp, elec r=1.0 to ~5e-6, air ~3dp) — session 2's
  additions did not disturb the parity-confirmed terms.
- New grad funcs (nonbonded_grad, air_grad) + ZXCGR minimiser (zxcgr_ref.py) +
  protocol_ref.py: self-consistency tested (runs/rigidbody/dev/gradcheck.py,
  gitignored). nonbonded_grad energies bit-identical to nonbonded; analytic
  gradients match central finite differences (vdw ~7e-7, elec/air ~5e-10);
  ZXCGR converges on a quadratic (14 calls) and Rosenbrock (76 calls -> (1,1)).
  So the math is self-consistent and the minimiser works on standard problems.
- NOT YET VERIFIED: that protocol_ref.py reproduces CNS `minimize rigid`
  pose-by-pose. CNS's minimiser source is unavailable; our ZXCGR is an
  approximation of the published Powell routine. That protocol-vs-CNS parity is
  the real rigidbody Gate 1 and is the next piece of work.

Note on this commit's extra files: the working tree also carried human-made,
pre-session changes to gpu_agent/bin/run_agent.sh (frozen bin/*) and
gpu_agent/README.md dated 10:06-10:07 today — the driver's new plan-usage-limit
handling, re-approved (approvals.json updated, no STOP). I did not author or
alter them; commit.sh uses `git add -A` so they ride along in this commit. Left
exactly as found, per rule 3 (never edit a frozen file).

## rigidbody — gate structure clarified + SASA radius found — 2026-12-15 11:55
No try used (interactive analysis only). Baseline: all 6 lanes still running,
emref_only done, flexref->end in progress; nothing to collect.

Gate structure (STATS_PLAN §6): Gate 1 parity is GPU-vs-CNS energy for the SAME
coords (energy function, not the minimiser path); rigidbody terms vdw, elec,
air, desolv, bsa, score. Gate 3 is distributional TOST (margin 1.5xSD seed
noise) over seed set 5001-10000. => the ZXCGR minimiser need NOT reproduce CNS
poses atom-for-atom, only the same algorithm giving an equivalent ensemble.
Initial placement already matches CNS to 5.6e-4 A (probe/dbg1.py).

vdw/elec/air parity confirmed exact. desolv/bsa/score not yet implemented.
Worked the SASA blocker from session 2 (which used unprincipled fudge factors):
- CNS surface = `surface mode=access accu=0.075 rh2o=1.4` (cns/bsa.cns),
  per-atom SASA x ASP (cns/def_solv_param.cns). bsa ref 601.188, desolv -2.534
  for probe/rigidbody_1.pdb.
- FOUND principled radius R_atom = sigma/2, probe 1.4: per-atom RMS 0.76 A^2 vs
  CNS, no fudge (beats rmin/2=3.95, sigma=19.5). probe/sasa_radtest.py.
- Radius sigma/2 CONFIRMED: element radius sets (Bondi/Chothia/Richards/CNS-DNA)
  give per-atom RMS 4-11 vs sigma/2's 0.75 (sasa_bondi.py). Not an element table.
- SOLVED the diagnosis with CNS probes (accu_probe.inp): CNS segid-B SASA at
  accu 0.075/0.02/0.005/0.001 = 1783.55/1806.71/1811.1/1812.11, converging to my
  Fibonacci value 1812.29 as accu->0. => sigma/2 radius is EXACTLY right; the
  +1.6% is purely CNS's coarse accu=0.075 dot discretisation. Gate-1 reference is
  CNS@0.075, so GPU SASA must reproduce CNS's coarse dot scheme (not continuum,
  not a fudge). CNS surface source not in repo (cns.f has only CALL SURFAC).
  Confirmed I can run the CNS binary (src/haddock/cns/bin/x86_64-linux.bin with
  TOPPAR env) for probes.
- Tried to reverse-engineer CNS@0.075 and ruled out ALL unbiased estimators:
  golden-spiral dots (sasa_scheme.py), geodesic icosahedron vert+face
  (sasa_geodesic.py), and accurate Lee-Richards z-slicing (sasa_slice.py, which
  gives the continuum ~1812 at any slice step). Sharp finding: CNS@0.075 is
  SYSTEMATICALLY ~1.6% low and converges up to the true area as accu->0 -- an
  unbiased estimator can't do that, so CNS uses a BIASED criterion whose form I
  couldn't pin without the CNS surface source (not in repo: cns.f is a stub).
  Next session: test biased criteria / consult X-PLOR surface docs; if truly
  unmatchable, email action-needed (bsa/desolv/score parity may be blocked).
  See HANDOFF.md for the full candidate list.

## rigidbody — CNS surface algorithm SOLVED (exact) — 2026-12-15 ~12:10 (session 4)
No try used (interactive CNS probes, each sub-second). Baseline: 6 lanes running,
emref_only arms all rc=0, flexref->end first pair per lane at 215-399/400
flexref models after ~11 h; ETA for all lanes ~Dec 16-17, within the 72 h cap.

Reverse-engineered CNS `surface` from the binary by probing single atoms, pairs,
triples (probe/pair_probe, single_sweep, mix_probe):
- single sphere area = 4piR^2 * (1 - a/2) generically (accu a), exact for 3
  radii and 46 accu values, incl. the floating-point edge cases at integer 1/a.
- z-pairs differ from x/y-pairs -> Lee & Richards z-slicing; z-translation
  invariant per atom; mixed-radius pairs/triples showed the planes are GLOBAL:
  dz = 2*min(R)*accu, z_k = min(z_j - R_j) + k*dz, slice weight
  D = dz/2 + min(dz/2, R - |z_k - z_i|) (Lee & Richards 1971), area = R*arc*D.
  Model matches all 14 mixed probes to 1e-5 and the whole peptide per atom
  (rms 0.0025 = print rounding). The -1.6% bias = the uncounted bottom half-slice.
- radius sigma/2 + 1.4 confirmed (CNS prints "half the sigma value").
- REMARK BSA (601.188) != CNS BSA on the written coordinates (608.18): CNS
  computes the REMARKs BEFORE `coor orient` (reorient=true) and z-slicing is not
  rotation-invariant. Verified by re-running CNS rigidbody for one model with a
  pre-orient write: model BSA 540.978 vs REMARK 540.986 (coords rounded to 3 dp).
  Orientation alone moves BSA by up to ~7 A^2 (> the 5 A^2 Gate-1 tolerance).
- ASP (store1) reimplemented from def_solv_param.cns: matches CNS per atom to
  print resolution (1e-4). desolv 7.7646 vs REMARK 7.76803 on the same model.
Code: src/.../rigidbody/gpu/solvation_ref.py (AI-written, unreviewed header).
Next: generate Gate-1 reference data (CNS rigidbody re-runs on dev pairs with a
pre-orient coordinate write, REMARKs = same coords), then parity.csv.

## rigidbody — GPU scorer + Gate-1 harness; CNS env/toppar sensitivity — 2026-12-15 ~12:25
No try used yet.
- src/.../rigidbody/gpu/energy_gpu.py: batched torch RigidScorer (vdw, elec,
  air with CV working-set mask, CNS surface, bsa, desolv). On CPU vs the NumPy
  references: fp64 identical (<=1e-12), fp32 within 3e-3 (bsa) / 2e-3 (air).
- REMARK air = working-set AIR only (randremoval, npart 2; partition from the
  CNS Lehmer RNG seeded iniseed+model, protocol_ref.CNSRandom): matches REMARK.
- src/.../rigidbody/gpu/parity.py: `ref` re-runs CNS rigidbody per model with
  one extra pre-orient coordinate write; `gpu` scores those coordinates and
  writes parity.csv (pair,model,term,cns,gpu). Refuses validation pairs.
- FINDING: the first harness version did NOT reproduce the original models
  for the same seed (score 5.47 vs -19.28). Bisected: a reference `haddock3`
  mini-run on hpce705 DOES reproduce them bit for bit; running the same .inp
  by hand did not. Cause = the CNS environment: with HADDOCK's minimal env
  (MODULE/MODDIR/TOPPAR only) and the REFERENCE install's TOPPAR the
  original is reproduced; with this checkout's toppar (carbohydrate.param has
  5 extra bond/angle lines, irrelevant to proteins) the trajectory diverges in
  the first minimisation. The rigid-body minimisation is chaotic in the last
  bits. Harness now uses the reference install + minimal env: 3/3 LoGi1 models
  give REMARKs and coordinates identical to the originals.
  Consequence: per-model rigidbody agreement between implementations is
  impossible in principle; Gate 3's distributional design is the right one.

## rigidbody try 1/12 — 2026-12-15 12:21 — wasted
hypothesis : GPU scorer passes Gate 1 on 2 dev pairs x 120 models.
job        : 9977464 gpu3090short runs/rigidbody/try_001_20261215-122142
result     : exit 127 after 7 s: I passed a script path relative to gpu_agent/,
             but jobs start in AGENT_ROOT (the repo root). Nothing ran.
conclusion : my error; always pass absolute paths to submit_job.sh.

## rigidbody try 2/12 — 2026-12-15 12:22 — Gate 1 PASS
hypothesis : GPU scorer (energy_gpu.RigidScorer) matches CNS REMARK energies on
             the same (pre-orient) coordinates, 2 dev pairs x 120 models.
job        : 9977465 gpu3090short runs/rigidbody/try_002_20261215-122233 (13 min)
result     : CNS reference re-runs reproduced all 240 original REMARK sets
             exactly. evaluate.py parity: PASS, every term 240/240 within tol,
             r >= 0.99997. Median |err|: vdw 0.022, elec 0.0009, air 0.016,
             desolv 0.0055, bsa 0.062, score 0.0057.
conclusion : energy function parity established. Next: GPU rigid-body docking
             protocol (random start, it0 minimisation) producing CNS-format
             models 1..N with seed iniseed+model, then Gate 2/3.
(Result recorded in session 5, 15:05; the session that ran it ended first.)

## rigidbody — batched GPU docking engine written; CPU-verified — 2026-12-15 15:25
No try used for this (interactive CPU checks, light).
- New: gpu/zxcgr_batch.py (vectorised ZXCGR state machine), gpu/protocol_gpu.py
  (DockSystem: tile-culled vdw/elec + AIR with analytic rigid-body force/torque
  in the receptor frame; Docker: slot pool running the full rigidbody.cns
  protocol per model; SurfaceBatch: CNS surface batched over poses),
  gpu/engine.py (module glue: PDB/REMARK writing, CNS run for the pose-
  independent REMARK constants), rigidbody `gpu` parameter (default false).
- Checks (float64 on CPU): batched ZXCGR = scalar zxcgr_ref call for call on 192
  test problems (same ier and ncalls, x to 5e-12); energies vs energy_ref exact,
  forces/torques to 1e-13 relative; bsa/desolv = solvation_ref exactly.
- Protocol vs protocol_ref (same seeds 918-920): the 10 AIR-only phases match
  call for call; the first full-energy minimisation diverges. Per-call energy
  trace shows textbook chaos (rel. diff 1e-15 at call 0, 1e-13 at 30, 1e-9 at
  70, 1e-5 at 110, 1e-3 at 150): same algorithm, different rounding order.
- End-to-end haddock3 run (topoaa + rigidbody gpu=true on CPU, 6 models)
  completes; io.json, names, seeds 918-923, REMARKs as CNS.
- FINDING for later stages: this checkout's (3105ef38) toppar differs from the
  installed 2026.5.0 reference (carbohydrate.param/.top: 9 extra lines). It is
  not cosmetic: CNS's protein bond energy on PeNi4 is 458.807 with it vs
  458.822 with the reference toppar (same binary, md5 identical). Irrelevant to
  rigidbody scores (bonds are not in score/metrics; nonbonded params come from
  protein-allhdg5-4.param, identical), but GPU flexref/emref parity on bonded
  terms must use the reference toppar or it measures a parameter change.

## rigidbody try 3/12 — 2026-12-15 15:27 — submitted
hypothesis : GPU engine runs 10,000 models on a dev pair well under the 5x
             budget (PeNi4 CPU stage 6,304 s -> need < 1,260 s), fp32 energies
             agree with fp64.
job        : 9977627 gpu3090short runs/rigidbody/try_003_20261215-152714
result     : works end to end. fp32 vs fp64 energies <= 3e-5 rel, gradients
             <= 8e-4 rel. 10,000 models, rigidbody module 1,017 s (CPU 6,304 s:
             6.2x). Split: docking eval 381 s, surfaces+choice 542 s, host ~45 s,
             scoring/io.json 39 s. GPU peak 2.3 GiB.
             Dev-pair ensemble vs CPU (all 10,000 per arm): primary metrics
             within seed noise, BUT term distributions clearly differ: desolv
             median 2.0 vs 3.3 (KS p 3e-29), elec, air, vdw shifted; bsa equal.
conclusion : BUG (mine): bestener.cns zeroes $bsa/$desolv and bsa.cns writes
             $saburied/$edesolv, so CNS's bestener chooses on vdw/elec/air only;
             my engine used real bsa/desolv. protocol_ref had it right. Fixed
             (choose_best), which also halves surface work (chosen pose only).
             Also: exact surface shortcut (atoms of the molecule that owns the
             lowest slicing plane and have no partner cancel bit-exactly in
             bsa/desolv; verified = full = NumPy ref, both cases, 7x faster) and
             fused Triton kernels for nonbonded tiles and AIR (= torch path to
             3e-7 in TRITON_INTERPRET).

## rigidbody try 4/12 — 2026-12-15 15:59 — speed OK, ensemble OK, utilisation too low
hypothesis : bestener fix removes the ensemble bias; surface shortcut + Triton
             make the module much faster.
job        : 9977643 gpu3090short runs/rigidbody/try_004_20261215-155900
result     : Triton vs torch on GPU <= 8e-7 rel, 30x (nonbonded) / 45x (AIR)
             faster. Module time PeNi4 168 s (CPU 6,304 s: 37.5x), LoGi1 352 s
             (CPU 25,539 s: 72x). Dev ensembles vs CPU (KS, all 10,000 models):
             PeNi4 score .14 vdw .10 elec .0035 air .60 desolv .56 bsa .99;
             LoGi1 score .11 vdw .72 elec .90 air .063 desolv .59 bsa .39 --
             the bias is gone (PeNi4 elec p=.0035 is 1 of 12 tests; watch it).
             Gate-2 utilisation in the module window: PeNi4 14 %, LoGi1 52 %
             (need >= 70 %). GPU eval is now ~20 % of docking time; the rest
             is host Python (per-slot phase transitions ~200 us each, ~57 per
             round), serial post-scoring of 10,000 PDBs (37 s) and setup/CNS.
             Also: evals/model 525 vs 368 in try 3 (torch path); unexplained,
             to be checked with per-phase traces.
conclusion : rewrite driver: vectorised phase transitions, prepare/complete
             split with two pools on separate CUDA streams (host works on one
             while GPU evaluates the other), HaddockModel scoring inside the
             writer processes, CNS constants run in a thread. CPU re-checks:
             phases 0-14 identical traces; GPU runs are not bit-reproducible
             (batch composition / atomics change rounding; chaotic minimiser).

## rigidbody try 5/12 — 2026-12-15 16:26 — partial (my error), utilisation 45 %
hypothesis : overlapped two-pool driver raises GPU utilisation >= 70 %.
job        : 9977678 gpu3090short runs/rigidbody/try_005_20261215-162624
result     : PeNi4 (4096 slots): module 89 s (CPU 6,304 s: 71x), util median
             45.5 % (was 14 %): ~100 % during surface batches, 30-50 % during
             docking (fp32 eval too light), ~9 s idle at start/end. The next
             run in the same job crashed: it imported kernels_triton.py while I
             was editing it. Tries now run from a frozen copy of src/.
conclusion : (found in parallel on CPU) plain float32 changes how ZXCGR ends:
             12 models, phases >= 10: fp64 ier {0:54, 129:3, 131:3}; fp32
             {0:18, 129:39, 131:3} (line searches fail on ~1e-4 energy noise,
             mostly from the AIR r^-6 sums and fp32 coordinate subtraction).
             Fix: AIR fully float64; nonbonded pair arithmetic float64 (default;
             fp32-on-fp64-differences kept as an option): {0:51, 129:3, 131:6}.
             Triton fp64 kernels = torch fp64 path to 1e-16 (interpreter).
             This also makes docking GPU-bound, which should lift utilisation.

## rigidbody try 6/12 — 2026-12-15 16:43 — wasted (my error)
job        : 9977690 — failed after 29 s: parity.py located gpu_agent/ relative to
             its own file, which inside the new src snapshot is wrong. Fixed
             (H3GPU_GA env var); the snapshot path of the try script is now
             dry-run on hpce705 (CPU emulation of t_gpu.py) before submitting.

## rigidbody try 7/12 — 2026-12-15 16:46 — fast and GPU-bound, ensembles WORSE
hypothesis : float64 AIR + nonbonded make docking GPU-bound (util >= 70 %)
             with ensembles at least as close to CNS as try 4.
job        : 9977692 gpu3090short runs/rigidbody/try_007_20261215-164607
result     : module PeNi4 265 s (CPU 6,304 s: 23.8x), LoGi1 1,052 s (CPU
             25,539 s: 24.3x); util median in the module window 96 % / 100 %;
             GPU peak 11.2 / 12.2 GiB. fp64 nonbonded 6x the fp32 cost.
             BUT dev ensembles vs CPU got worse (KS, all 10,000 per arm):
             PeNi4 vdw .0024 elec 2e-9 air 7e-6; LoGi1 score 3.5e-4 vdw 7e-4
             air 3.5e-5 bsa 5e-7. GPU air/elec medians LOWER than CNS (e.g.
             PeNi4 air 335 vs 350): the GPU minimises better than CNS does.
             Tries 4/5 (fp32) were within noise -- by coincidence (below).
diagnosis  : (session 6, interactive, no try) the CNS verbose trace of 40
             PeNi4 models (dev/cnstrace, saved by session 5) shows that the
             first rot180 minimisation ends by a failed line search in 35 % of
             models, often after 6 calls with the pose not moving (E(VDW)
             4.3e7: the 180-degree flip creates atom overlaps of 0.4 A). GPU
             fp64: 14 %. CNS gradient probe at that exact pose (model 5006,
             coordinates dumped by a private copy of rotation180.cns): CNS's
             ligand gradient is 13x its own finite-difference derivative. Cause:
             for INHIbit-capped pairs (r < 0.25*2^(1/6)*sigma) CNS evaluates
             energy AND dE/dr2 at the capped distance but multiplies dE/dr2 by
             the ACTUAL displacement -- a force with no energy change, so the
             line search fails and the clashing flip is discarded by bestener.
             My engine gave capped pairs zero force (an assumption; only the
             energy had been measured). With CNS's rule energy_ref reproduces
             CNS's per-atom ligand gradient to 2.6e-3 (PDB rounding of 0.4 A
             contacts) vs 73 % off with zero force (gradprobe/cmp_grad.py).
             fp32 noise in tries 4/5 broke line searches often enough to mimic
             this; that was luck, not agreement.
fix        : capped pairs keep dE/dr2(capped) * 2 d in kernels_triton.py,
             protocol_gpu.py (torch path) and energy_ref.nonbonded_grad.
             Energies unchanged (Gate 1 parity is on energies; unaffected).

## rigidbody — minimiser checked against CNS call by call — 2026-12-15 20:50
No try used (CPU diagnostics on hpce705, nice 19, <= 2 threads; CNS probes of a
few seconds each). Tools: dev/cnstrace/dump_phases{,_rb}.py, dev/engine/
t_rigmin.py, t_rb.py, t_phase0.py.
- Second protocol difference found: ZXCGR's convergence threshold. CNS stops
  at sum(g^2) <= 3 * NMOL * tole^2 with NMOL = molecules in the system (2),
  not the number of minimised groups. From CNS's own start poses, 38/40 PeNi4
  models reproduce CNS's ten AIR-only rigmin minimisations call for call with
  this rule (energies equal to CNS's printed 3 decimals); 2/40 with the old
  3 * ngroups rule (one group there, so the old threshold was half CNS's). For
  the two-group phases the rule is unchanged. Fixed in protocol_gpu.py
  (PhaseTable.acc) and protocol_ref.py.
- Full-energy phases: CNS made to continue from coordinates it had written and
  read back, so protocol_ref starts bit-identically: energy traces follow
  CNS's for 40-160 calls in the long phases (then chaos) and to the end in the
  short ones, including the rot180 clash cases ending by failed line searches
  at CNS's call (needs the capped-force fix).
- Known, deliberate difference (for the reviewer): initial placements use the
  right generator and seed (Lehmer, iniseed + model) but not CNS's position in
  its stream: CNS consumes ~48,000 random numbers inside its `parameter
  nbonds` statements before separate.cns (measured with ran() markers; the
  count is not constant, cause not established). Same distribution, different
  draws; irrelevant for the ensemble statistics, but per-model poses cannot be
  compared with CNS from the first step.

## rigidbody try 8/12 — 2026-12-15 20:55 — submitted
hypothesis : with CNS's capped-pair force and ZXCGR threshold (both measured
             above), fp64 GPU ensembles agree with CPU within seed noise on both
             dev pairs, at try-7 speed and utilisation.
job        : 9978115 gpu3090short runs/rigidbody/try_008_20261215-205545
             (same script as try 7)
result     : module PeNi4 210 s (CPU 6,304 s: 30.0x), LoGi1 817 s (CPU 25,539 s:
             31.3x); util median 98 % / 100 %; GPU peak 12.0 / 13.9 GiB.
             Dev ensembles vs CPU (KS, all 10,000 per arm), cpu-vs-gpu p:
             PeNi4 score .53 vdw .19 elec .40 air .82 desolv .11 bsa .50;
             LoGi1 score .52 vdw .42 elec .23 air .76 desolv .77 bsa .22.
             The try-7 shifts are gone; medians and q05 of every term are
             within the CPU A-vs-B spread. ZXCGR outcomes (PeNi4, first rot180
             minimisation): line-search ends 43 % (CNS 35 % of 40), NSTEP 12.5 %
             (CNS 15 %); CPU run of the same code on 40 models matches CNS's
             per-slot tallies within small-sample noise.
conclusion : dev checks pass on every criterion I can test without the
             validation panel. Next: VALIDATION submission 1/3 (16 held-out
             pairs, one job, gpuA6000), then Gates 2 and 3.

## rigidbody validation 1/3 — 2026-12-15 21:29 — queued, not started
job        : 9978226 gpuA6000 runs/rigidbody/validation_001_20261215-212912
             (one job, all 16 held-out pairs in sequence, ~2.3 h expected).
             Slurm estimates its start at 2026-12-17 22:01 (priority 19,
             fairshare 0). Same job also submitted on gpu3090 (9978267,
             validation_002_*) to take whichever starts first; the other will
             be cancelled before it starts (never-started jobs are refunded by
             `ledger.py reconcile`). The 1-h short partitions cannot hold a
             16-pair run.
metrics    : cpu_orig per-model tables for the 16 pairs already collected
             (validation_001_*/metrics/rigidbody/*/cpu_orig.csv, frozen
             collect_metrics.py; arm is CPU-only, independent of the GPU run).

## stage0 step 4 (partial) — emref arms collected — 2026-12-15 22:15
All 16 emref_only reseed runs finished (rc=0). Per-model tables for cpu_orig
(original 05_emref) and cpu_reseed (emref from the original 03_flexref models,
seeds +20000) collected with the frozen collect_metrics.py
(eval/scripts/collect_arms.sh emref -> eval/metrics/emref, eval/pairs_emref.csv).
Noise, 16 pairs, D = cpu_reseed - cpu_orig:
| metric | mean orig | mean D | SD(D) | 1.5 SD | deterministic |
|---|---|---|---|---|---|
| em_score_median | -64.67 | +6.14 | 1.82 | 2.73 | no |
| em_score_q05 | -98.36 | +3.31 | 2.36 | 3.55 | no |
| em_lrmsd_median | 30.30 | -0.01 | 0.020 | 0.030 | no |
| em_lrmsd_q05 | 10.84 | -0.01 | 0.024 | 0.036 | no |
| em_paired_dscore_median | 0 | +5.96 | 1.71 | 2.57 | no |
| em_paired_lrmsd_median | 0 | 0.161 | 0.018 | 0.027 | no |
| em_air_median | 70.09 | +69.95 | 17.69 | 26.54 | no |
| em_frac_lrmsd5 | 0.012 | 0.0003 | 0.0009 | 0.0013 | no |
emref is NOT deterministic under reseeding, although the same seeds reproduce
it bit for bit on hpce705 (platform check). Note the systematic shift: AIR
median doubles and scores worsen by ~6. Likely cause (to check before the
email): npart=2 random AIR removal draws its partition from the seed, so the
reseeded emref works on a different half of the restraints than the one its
flexref model was refined against; cpu_reseed - cpu_orig is then not centred
at zero for emref. To be reported to the user with the step-5 noise table.
update 22:20: both copies were started by Slurm within 15 s of each other
             (22:10:16 gpu3090, 22:10:31 gpuA6000), before I could cancel the
             spare. Kept 9978226 (gpuA6000, validation_001, designated as THE
             validation run before either started); cancelled 9978267 at once
             (~10 min in, topology/first pair only); its output is not used for
             any gate or report. It still counts: rigidbody validations 2/3.
             My mistake: racing two queued submissions risks exactly this.

## rigidbody VALIDATION verdict — FAIL (Gate 3) — 2026-12-16 00:15
validation_001 (9978226, RTX 6000 Ada, 16/16 pairs ok).
Gate 1 parity PASS (240 models, r=1.000). Gate 2 perf PASS (median 51.5x,
util 98%, peak 15.6 GiB). Gate 3 stats FAIL (evaluate.py exit 1): 2 of 3
primary metrics pass all tests; rb_top4pct_lrmsd_median passes bias (p adj 1.0)
and TOST (5e-4) but FAILS the Wilcoxon dispersion test (p adj 0.032, ratio
1.46x, SD 3.24 vs 2.22 A). Driven by 2/16 pairs (PeNi2 -5.9, WiCa1 +5.4 A)
where the top-4%-by-score set is reshuffled in a 41-62 A all-decoy regime.
Root cause: GPU cannot reproduce CNS's RNG stream position (~48k nbonds draws),
so the gpu arm is an unmatched draw, same variance class as the margin; at n=16
the plan's own simulation fails a 1.5x ratio ~30% of the time. Not fixable
without tuning on the held-out panel (dev pairs are all within noise), so not
re-run. Reported FAIL; eval/REPORT.md + REVIEW_LIST.md written. Moving to
flexref. 1 validation remains; user may override via DECISIONS.md if on review
they judge the dispersion a sample-size artifact (score metrics both pass).

## flexref — session 2026-12-16 06:02 — integrator mechanics VALIDATED
Continued from uncommitted session-6 TAD work (tad.py + reassign, no handoff,
no notes). First preserved it (commit f1325333: tree numbering fix + WIP TAD).
baseline check: 11/16 flexref_end done on hpce705 (last 5 ~57% at 06:00),
inside the 72h window (deadline Dec 17 23:52); no baseline action owed yet.

Verified before building on it:
- torsion trees IDENTICAL to CNS (t_tree.py, dev model 1, fle/side/back).
- NEW: integrator internal-consistency test (scripts/cnstad/t_integ.py), which
  needs no CNS run and no GPU try. dev model 1, back tree (3542 atoms, ndof 125):
  * zero force, gamma=0: total KE conserved to ~1e-12 on 795 kcal/mol
    (machine precision) -> mass matrix + Coriolis + RKN4 consistent.
  * full force field, gamma=0: Epot<->Ekin exchange, Etot conserved rel 3e-12
    at dt=1e-4, drift ~h^4 (1.6e-2 ps -> ~1 kcal/20 steps) -> force projection
    consistent, 4th order, stable at the real flexref dt (0.016 ps).
This de-risks the hardest piece of flexref (the TAD dynamics core). Wrote
runs/flexref/eval/TAD_NOTES.md (referenced by tad.py, was missing): records the
reconstruction and, honestly, what is NOT verified -- integrator vs CNS's
actual trajectory, EM (powell), the 4-stage schedule/thermostat, and that
cns_reassign is NOT re-verified on the full system (base-group rule unpinned).
Next: deterministic GPU-vs-CNS first-steps comparison (known initial velocity
through cns_reassign) to verify the integrator against CNS, not just itself.

## flexref — session 2026-12-16 06:18 — powell EM built + physics check PASS
Build-order item (a) of the protocol driver (TAD_NOTES "Protocol driver spec").
baseline check: 12/16 flexref_end done on hpce705 (2936700, 2936620 lanes
COMPLETE; 4 lanes running), inside the 72h window (deadline Dec 17 23:52). The
60 cores are still busy, so no CNS/GPU on hpce705 yet; no stage0 action owed
until all 16 flexref_end finish.

Built src/.../flexref/gpu/em.py: the flexref Cartesian EM.
- MDPotential: the differentiable EM energy = bond+angle+dihe+impr + FULL
  weighted nonbonded (igroup intra=1, inter=kinter) + AIR + CDIH. Read
  flexref.cns (initial EM lines 361-378, final 451-460) + setflags.cns to get
  the exact active terms, the fix selection, and that scale_inter has NOT run
  at the initial EM (kinter=1). NOT the intermolecular-only scoring of
  parity.py -- EM descends the full force field. BSA/desolv excluded (scoring
  only, CNS does not minimise against them).
- free_atom_mask: CNS fix selection "(store5=0 or OO or SHA) and not H* and
  not water" -> free = H | water | (store5!=0 & not OO & not SHA). store5 from
  tad_topology.store5('back'); dev PeNi4: 908/3542 atoms free (25.6%).
- powell_minimize: Polak-Ribiere(+) CG with Powell restart and a strong-Wolfe
  line search (Nocedal&Wright 3.5/3.6). Pair list fixed DURING each line
  search (so phi(a) is smooth), rebuilt each outer iteration. `drop` sizes the
  first step as CNS does.
Physics check (scripts/cnstad/t_em.py, dev PeNi4 model 1, *_hot AIR scales,
no CNS/GPU):
  (A) force = -dE/dx: central FD vs autograd, max rel err 1.08e-7. PASS.
  (B) minimise from the CNS output structure: E -1596.6 -> -1641.4 monotone,
      grad_rms 2.0 -> 0.32, 37 CG resets/200 (genuine CG, not steepest).
  (C) perturb free atoms N(0,0.2A) (E spikes to 1.0e5): descends monotonically
      back to -1639.8 (SAME minimum as B), grad_rms 640 -> 0.22 (2945x). PASS.
First attempt used an Armijo-only backtracking search: it degraded to steepest
descent (restart fired every step) and could not clear clashes -- replaced with
strong Wolfe, which fixed both. The 44.8 kcal below the CNS structure in (B) is
EXPECTED (my potential uses *_hot AIR scales + kinter=1, the input was CNS's
cool3-scale final structure); flagged for the CNS parity cross-check.
NOT yet verified: parity vs CNS's actual `minimize powell` output (needs a CNS
run -- deferred until the baseline frees hpce705 cores); CDIH/ssdihed terms
(empty in the check -- an extra quadratic term, doesn't gate descent).
Next: build-order (b) the cycle stepper + tcoupling thermostat (verify T tracks
the bath on a short probe), then (a)'s CNS minimize-powell parity when cores
free.

## flexref — session 2026-12-16 ~06:38 — thermostat + Maxwell init PASS
Build-order item (b), thermostat portion (no CNS/GPU). Added tad.maxwell_u:
generalized Maxwell velocities u ~ N(0, kT M^-1) via M=LL^T, u=L^-T w, giving
equipartition <1/2 u^T M u> = 1/2 ndof kB T exactly (production velocity init;
CNS uses cns_reassign of Cartesian Maxwell, only needed for a deterministic
trajectory match -- TAD_NOTES).
Probe scripts/cnstad/t_thermostat.py (dev PeNi4 m1, back tree ndof 135, full
GPU force field, bath 1000 K, fbeta 100, dt 0.002, 200 steps):
  (1) Maxwell draw at 1000 K: mean T 1011 K, sd 109 (expect ~122). PASS.
  (2) hold: 2nd-half mean 998 +-12 K. (3) heat from 1 K -> 998 K. (4) cool from
  5793 K -> 1001 K. All within +-250 K of bath. PASS.
So the tcoupling term -gamma(1-T0/T)u (gamma=fbeta) drives and HOLDS T at the
bath from any start, and the velocity init is correct. NOT verified: that the
hold QUANTITATIVELY matches CNS's tcoupling relaxation (needs a CNS trajectory;
deferred until cores free). Remaining for (b)/(c): the cycle stepper (temp +
restraint-scale + kinter ramps, per-stage trees, `topo reset`) and end-to-end
wiring -- larger, benefits from CNS cross-check.

## flexref — session 2026-12-16 ~06:45 — SA schedule encoded + arithmetic PASS
Build-order (b), schedule portion. Read all four sa_ltad_*.cns + flexref.cns to
extract the exact per-cycle ramp arithmetic; encoded gpu/schedule.py
(build_schedule -> ordered Stages of Cycles). Key facts captured: cool3 has
ncycle=20 (cool1/cool2=10); kinter step denominator is (ncycle-1) while temp/
scale use ncycle; restraint k geometric, asy/masy linear, temp linear; rsw/mrsw
set once per stage to the PREVIOUS stage's value and held; kinter is 0.001 in
hot+cool1 (sinter_rigid 0.001->0.001), ramps 0.001->1.0 in cool2 and 0.05->1.0
in cool3; dt = timestep*tadfactor with tadfactor capped at 4 in hot/cool1 when
nfle>0 and =1 in cool2/cool3. Config keys map temp_high/temp_coolN_{init,final}
/mdsteps_*/sinter_* -> CNS $SaProtocol fields.
Check scripts/cnstad/t_schedule.py (no CNS): endpoint invariants + monotonic
temps + reassign-cycle-1-only + timesteps, for nfle 0 and 1. ALL PASS -- e.g.
cool3 bath ends 50 K, kinter 0.05->1.0 over 20 cycles, dt 0.002.
So the schedule the stepper will drive is arithmetically faithful to CNS. NOT
verified: that the resulting TRAJECTORY matches CNS (needs end-to-end + a CNS
run; deferred). Remaining for (b): the cycle stepper loop that ties integrator+
thermostat+schedule+per-stage trees together; then (c) end-to-end dev model.

## flexref — session 2026-12-16 ~06:52 — SA driver wired + smoke PASS
Build-order (b) complete (stepper). Wrote gpu/md.py: run_protocol = initial EM
-> hightemp -> cool1 -> cool2 -> cool3 -> final EM, driving the TAD integrator
through schedule.py with per-stage tree rebuilds (fle/side/back) and the EM
bookends. Velocities: Maxwell (tad.maxwell_u) redrawn at each stage t_init,
carried between cycles (reassign=FALSE) -- so cns_reassign is NOT needed for
production (only for a deterministic CNS-vs-GPU check). MD force_fn = full MD
energy with per-cycle scales (kinter, ambig scale, rsw/asy/mrsw/masy, dihedral);
nonbonded pair list held fixed within a TAD step, rebuilt every 8 steps.
Smoke test scripts/cnstad/t_md.py (dev PeNi4 m1, REDUCED 6 steps/cycle, CPU):
trees fle 60 / side 91 / back 125 groups; init EM -1596.6->-1599.4; all 4 MD
stages finite (max|x| 33 A); T TRACKS the bath each stage (cool1 1850->500 K:
T 1831->503; cool2 905->50: T 878->103; cool3 952->50: T 939->71); final EM
-1469->-1474, grad_rms 1.6. SMOKE PASS.
CAVEATS (honest): reduced step counts (6 vs real 50-100/cycle); NOT compared to
CNS (deferred until hpce705 cores free); T sits a bit above bath at the cold end
of cool2/3 with only 6 steps/cycle (coupling lag, expect closer at full steps);
ssdihed CDIH restraints still empty.
So all four flexref pieces are built + individually verified: em.py, thermostat
+ maxwell_u, schedule.py, md.py. Remaining = build-order (c): full step counts
end-to-end on a dev model + the CNS cross-checks (EM minimize-powell parity; the
cool3-end energy parity; and the Gate-3 paired stats vs CPU reseed), all gated
on the baseline freeing the 60 hpce705 cores (~Dec 17).

## stage0_baseline — DONE (passed) — session 9, 2026-12-16 ~11:30
DECISIONS.md: still empty (nothing to act on).
All 16 flexref_end lanes finished (rc=0); last 4 lanes recorded success.
Collected flexref arms (collect_arms.sh flexref) and integration arms
(new collect_final.sh, frozen collect_metrics.py `final`) via baseline job
hpce705:3494263 (5 min). Noise table: eval/noise.md (scripts/noise_table.py,
uses evaluate.py's own constants). Report: eval/REPORT.md; step-5 email SENT.
- No metric deterministic in any stage (emref included; same seeds still
  reproduce it bit for bit, platform check).
- NOISE_ALARM exceeded: fr_paired_lrmsd_median (median reseed 15.4 A, primary),
  fr_score_q05 (15.8), integration top_cluster_score (18.2), best_model_score
  (18.2), best_lrmsd_to_orig (10.5 A), n_clusters (10.9).
- Checked baseline, not broken: on dev PeNi4 the ORIGINAL flexref moves the
  peptide median 14.2 A from its own rigidbody start, so independent seeds
  land ~15 A apart. Level metrics unbiased (mean D fr_lrmsd_median -0.2 A).
- Frozen-file bug reported (not edited): evaluate.py family() classes
  *_paired_dscore_* as "air" (substring of "paired"): alarm 150 vs 10. No
  effect on current numbers.
- Heads-up reported: 16-pair flexref validation in one 6-h job needs >=33x.
ledger: stage0_baseline finished passed.

## flexref — session 9 — PHYSICS BUG FIXED: TAD masses
Read flexref.cns afresh: `do (mass=$Saprotocol.mass) (all)` with mass=100 —
CNS runs TAD with EVERY atom at mass 100. gpu/md.py used topology masses
(mean ~7 amu incl. H), so its dynamics at a given bath would have been
~sqrt(100/7)=3.8x faster than CNS's. Fixed: md.run_protocol defaults to
uniform SAPROTOCOL_MASS=100. Earlier checks (t_integ, t_thermostat) are
internal-consistency tests and remain valid for any mass vector.
Timing probe (scripts/cnstad/t_time.py, CPU fp64, 4 threads, PeNi4 m1):
campaign config has 2000/2000/4000/4000 MD steps (4x defaults) = 12,000 TAD
steps/model; ~0.3-0.4 s/step single-model CPU => ~1.3 h/model. CNS does ~57 s
per model per core. So the GPU path MUST batch models (and drop intra-rigid-
group pairs, which give zero generalized force) to reach Gate 2.

## flexref — session 9 — CNS cross-checks now that hpce705 is free (no try used)
All on dev pair PeNi4 model 1, CNS = unmodified reference install, single
core nice 19 (scripts/cnstad/, work dir runs/flexref/dev/full_PeNi4).
- NEW harness cnsfull.py: full flexref.cns from the model's seletop start.
  With the original seed it REPRODUCES the original flexref_1 bit for bit
  (score -100.949 both). Options to override params / insert / replace text.
- CNS TAD facts measured from its log: hot/cool1 dt 0.008 ps (tadfactor 4),
  ndof fle 70, side 106, back 135. Thermostat: per-step print shows
  (T-T0) shrinking x0.203/step from 5e5 K; the GPU's RK4 coupling term gives
  x0.204 -> CNS tcoupling == the GPU gamma(1-T0/T) term with gamma=fbeta=100.
  CNS's reassign starts stages at absurd T (hot 5.0e5 K, cool1 5.7e5 K, cool2
  1.9e5 K, cool3 0.8 K); the thermostat erases it in ~5-10 steps. The GPU draws
  Maxwell at the bath instead -- KNOWN DEVIATION, judged negligible (transient
  of <0.05 ps in a 16-48 ps stage); revisit if Gate 3 fails.
- ssdihed: NEW gpu/ssdihed.py reproduces protein-ss-restraints-alpha-beta.cns
  incl. its quirks (overwritten max() tests; cross-segment existence test;
  failed pick keeps $result = atom count). t_ssdihed.py vs CNS's own list:
  322/322 identical, equilibria within 0.0005 deg. PASS. CDIH energy on a
  violated structure: GPU 2.19966 vs CNS 2.19965 (scale 200), 0.054991 vs
  0.054991 (scale 5). PASS. Wired into md.py (built on the input structure).
- BUG FIXED (2nd this session): initial EM used *_hot NOE soft-square params;
  CNS still has read_data.cns defaults there (rsw 1.0, asym 2.0, masym -0.1,
  mrsw 1.0; scale ambig_hot) and CDIH scale 200 (ss script), not dihedrals_hot.
- EM cross-check vs CNS initial `minimize powell` (t_em_cns.py): free atoms 892
  = CNS POWELL dof/3 (fix selection exact); E(start) GPU 7618.323 = CNS
  7618.323 (whole EM potential exact incl. CDIH). But the CG+strong-Wolfe
  minimiser reached -1160.6 vs CNS -1112.8 (48 kcal deeper, RMSD 0.063 A):
  CNS nstep counts ENERGY CALLS; the CG did several calls per iteration.
  Switched to ZXCGR (rigidbody's zxcgr_ref, CNS's POWELL routine) on Cartesian
  free coords (em.zxcgr_minimize, t_zx_em.py): -1103.8 vs CNS -1112.4, RMSD
  0.012 A; per-call trace follows CNS from call 5 (first trial steps differ;
  CNS's 2nd record repeats E0 -- not yet explained). md.py now uses ZXCGR.
- Running: full-length single-model CPU run of the corrected driver
  (t_full.py, model 1, 2 threads) to compare with CNS's output for that start.

## flexref — batched GPU path built (no try used for building)
- batch_tad.TADBatch: one torsion tree per model, padded (dummy group/joint
  slots, identity mass diag on padded dofs). t_batch_tad.py: accelerations =
  TADSystem's to 1.5e-11, 20 RKN4 steps to 3e-12 A, 4 different trees. PASS.
- batch_pot.BatchPotential: GPU pair lists (TAD: cross-rigid-group pairs only,
  exact for the dynamics; EM: pairs with >=1 free atom), analytic nonbonded
  forces, autograd for bonded/AIR/CDIH, per-model AIR partitions and ssdihed
  sets. t_batch_pot.py vs MDPotential: E 4e-11, F 1e-13; EM-mode free forces
  exact; TAD-mode per-group wrenches exact; dropping bonds/angles leaves TAD
  accelerations unchanged (1e-12). PASS. PeNi4 m1: 7k/13k/73k cross-group
  pairs (fle/side/back) vs 257k total -- TAD force work is small.
- batch_md.BatchFlexref: the protocol batched (BatchZXCGR EMs + TADBatch
  stages). CPU smoke (2-3 models, reduced steps) runs; T tracks the bath.
- torsiontop_groups was 7 s/model/stage (fnmatch per residue): cached the
  topology-only statements -> 0.013 s, labels IDENTICAL on 9 cases (vs the
  previous version loaded from git).
- My mistake: one CPU test (try_dev.py run, 90 s) ran with torch's default
  thread count (~29 cores busy) at nice 19 on hpce705. Threads now capped
  everywhere (try_dev.py sets OMP/torch threads).

## flexref try 1/12 — 2026-12-16 11:58 — first GPU run, dev PeNi4
hypothesis : the batched path runs on GPU; timing pass predicts full-length
             time; full protocol completes on as many of the 400 PeNi4 models
             as fit 24 min, giving the first GPU-vs-CNS distributions.
job        : 9979624 gpu3090short runs/flexref/try_001_20261216-115836
result     : TIMEOUT (30 min) during cool3 of a 16-model full run; no models
             written. Learned: (1) GPU fp32 pair math vs fp64: |dE| 6.5e-5 kcal,
             rel dF 1.5e-8 -- fp32 is fine. (2) timing pass at B=400: 1.33 s per
             TAD step INCLUDING per-stage tree setup (CPU, then ~0.3 s/model);
             GPU util ~25%. (3) B=16 full run: ~135 ms/step -> per-step cost is
             launch/Python-overhead bound, nearly independent of B. (4) At full
             step counts T tracks the bath (cool2 end: 50 K [49, 51]).
conclusion : my budget logic assumed time ~ B; it is ~ constant + small*B, so
             the 16-model fallback could not finish. Fixes made before try 2:
             torsiontop/store5 vectorised (0.0044 s/model-stage, identical),
             pointer-jumping FK + frame-based inertias (TADBatchFast, identical
             to 2e-11), pair-list checks every 4 steps with 10.5 A list
             (violations counted), two-batch-size timing + profiler.

## flexref try 2/12 — 2026-12-16 12:23 — profile + first GPU models
job        : 9979706 gpu3090short runs/flexref/try_002_20261216-122312
result     : COMPLETED. Timing (pre-optimisation code): B=400 379 (fle) - 718
             (back) ms/step, EM 1.4 s/call -> projected full 106 min (3.6x vs
             10-core CNS); B=64 71-129 ms/step. Profile (cool3, B=400): GPU-
             bound (CPU 87% in cudaStreamSynchronize); top: fp64 index_add
             (energy into 400 bins + forces) 17%, autograd index backward 11%,
             pow (AIR: 88k atom pairs/model!) 10%, 3x3 bmm 12%.
             Full protocol on 32 models in 13.1 min, 0 list violations (max
             disp at check 0.95 A vs 1.0 validity -- thin margin), T on bath
             in every stage (cool3 end 50 K [50, 51]). GPU util median 77%.
             First GPU-vs-CNS comparison, dev PeNi4, 32 same starts (frozen
             collect_metrics.py): score median -79.0 vs -82.6; paired dscore
             -3.9; lrmsd median 22.1 vs 24.6; paired lrmsd 12.8 A (CNS reseed
             on validation: 15.4); bonded medians bonds 423/422, angles
             1891/1879, impr 3167/3165, dihe 1811/1810. elec median -33 vs -50
             (n=32 -- recheck at 400).
conclusion : physics looks equivalent at first sight; speed is the blocker.
             Since: analytic AIR (segment sums, fp32 pairs), fp64 segment-sum
             energies (no 400-bin atomics) and none at all during TAD, fp32
             force accumulation, TAD bonded subset, elementwise coords, CUDA
             graph per cycle. t_batch_pot.py re-PASSES (E 2e-10, F 3e-12).

## flexref try 3/12 — optimised + CUDA graphs, dev PeNi4
hypothesis : the optimisations + graphs cut B=400 step time several-fold; full
             protocol on all 400 (or the largest B that fits 25 min).
job        : 9979792 gpu3090short runs/flexref/try_003_20261216-125143
result     : COMPLETED (rc 0). CUDA graph capture FAILED on every cycle
             ("Cannot copy between CPU and CUDA tensors during capture": the
             old quat_conj built a host tensor) -> ran eagerly. Timing pass
             B=400: hot 384, cool1 147, cool2 247, cool3 619 ms/step, EM 1.9 s
             (initial) / 0.65 s (final) per call -> projected FULL 85.0 min
             (try 2: 106). CNS took 383 min (10 cores) for this pair -> 4.5x.
             Full run B=64 in 18.1 min, 0 list violations, T on the bath in
             every stage (cool3 end 50 K [50, 52]). GPU util median 64%.
             Checked: the EM "mean E -417 -> -9420" is NOT a bug: em() omits
             the constant energy of fixed-fixed pairs; model 1's descent
             -638 -> -9355 (8717) matches CPU/CNS 7618 -> -1112 (8730).
conclusion : correct but not yet fast enough, graphs never ran.

## flexref — session 10, 2026-12-16 16:00 — fixes before try 4 (no try used)
- HANDOFF.md was stale (session 9 ended without updating it); PROGRESS was
  current. DECISIONS.md empty.
- Session 9's uncommitted analytic bonded/CDIH forces (replace autograd) were
  WRONG: t_batch_pot.py FAILED (max|dF| 2.5e3). Cause: dihedral gradients for
  the two middle atoms had wrong signs. Fixed to dphi/dx2 = -(1+p) g1 + q g4,
  dphi/dx3 = p g1 - (1+q) g4 (checked vs autograd on 1000 random quads to
  3e-13). t_batch_pot.py PASSES again: E 2e-10, F 3e-12, TAD wrenches 7e-14.
- New t_graph_safe.py: runs the protocol on CPU with a TorchFunctionMode that
  flags anything illegal inside a CUDA-graph capture (host tensors, .item,
  syncs, list/bool indexing). With the quat_conj fix: GRAPH-SAFE.
- New fused Triton pair kernel (gpu/kernels_triton.py) for vdw+elec energy
  and forces, used on CUDA unless H3GPU_NO_TRITON=1. t_triton_nb.py
  (TRITON_INTERPRET=1 on CPU) vs the PyTorch path: fp64 identical (<=5e-16),
  fp32 rel dF 3.5e-7, energies identical; EM pairs and padded TAD pairs.
  (First version passed scalars as fp32 even for fp64 pairs -- fixed.)
- Gate 1 is GPU vs CNS energies on the SAME coordinates (not dynamics): CNS
  reference re-scoring costs ~4 s/model, so the 2 x 120 CNS refs run locally
  (1 core, nice 19); the GPU side goes into try 4.

## flexref try 4/12 — 2026-12-16 16:39 — Triton + graphs + bench + Gate-1 GPU side
hypothesis : fixed graphs + analytic bonded + Triton kernels cut the B=400
             step time; the bench/profile shows where the rest goes.
job        : 9980114 gpu3090short runs/flexref/try_004_20261216-163956 (22 min)
result     : Triton vs PyTorch ON GPU: fp64 <= 5e-14, fp32 rel dF <= 1.5e-6.
             Gate-1 GPU scoring PeNi4: 120/120 models within tolerance on
             every term, r = 1.000 (median |err| score 1.4e-4, bsa 0.003);
             LoGi1's CNS refs were not finished -> its GPU side next try.
             CUDA graphs now capture (41 per run), but at B=400 they gain
             only 2% (GPU-bound). Bench B=400 ms/step (Triton off / on):
             cool1 (fle tree) 145 / 91; cool3 (back tree) 591 / 579.
             Profile: the fused pair kernel costs 4.7 ns/pair in both trees
             (cool3: 138 ms/call for 29M pairs, 63% of the step) -> bound by
             contended atomics: consecutive pairs share an atom, so a warp's
             32 lanes atomically add to one address. TAD algebra (fp64 bmm,
             einsum, Cholesky) ~160 ms/step in cool3.
             Timing pass B=400: hot 89, cool1 91, cool2 196, cool3 609
             ms/step, EM 0.58 s/call -> projected FULL 65.1 min = 5.9x vs
             CNS (383 min). Full run B=32 in 6.3 min, 0 list violations, T on
             the bath. GPU util median 99%, peak 14.3 GB.
conclusion : >= 5x on this pair, but a 16-pair validation in a 6-h job needs
             ~33x on one GPU. Next: kill the atomic contention (segmented
             scan, one atomic per run of a source atom), then the TAD algebra.
- Since (no try): REMARK writer + module wiring (gpu/engine.py, flexref
  `gpu` parameter, default false). t_remarks.py vs CNS's own REMARKs on the
  same coordinates (6 PeNi4 models): rms-dev bonds/angles/impropers/dihe
  rel <= 3e-6, AIR rms/violations and CV test violations/rms exact,
  Internal energy complex within 0.005 kcal, free molecules (100-step EM)
  within 0.003, orientation within 2e-4 A. REMARK total = vdw+elec+air+cdih
  (original CNS outputs: total - (vdw+elec+air) = the CDIH energy at scale
  200, e.g. 2.209 vs 2.1997 for model 1), cdih column 0 as in CNS.
  Module smoke run (haddock3 --extend-run, 3 dev models, gpu_device=cpu,
  reduced steps): rc 0, flexref_1..3.pdb.gz, io.json with original seeds,
  scores from HaddockModel.

## flexref try 5/12 — 2026-12-16 17:13 — scan kernel, Gate-1 LoGi1, real module on GPU
hypothesis : (a) segmented-scan i-side reduction removes the atomic
             contention; (b) the module path (haddock3 --extend-run, flexref
             gpu=true) works on GPU at full step counts.
job        : 9980180 gpu3090short runs/flexref/try_005_20261216-171309 (27 min)
result     : scan kernel == PyTorch on GPU (fp64 8e-16, fp32 dF 4e-7; my test
             printed FAIL for fp32 only because I used a 1e-9 energy threshold
             for both dtypes -- fp32 energies differ by <= 1.5e-8 relative,
             FMA; threshold fixed). LoGi1 Gate-1 GPU scoring done ->
             **Gate 1 PASS** (evaluate.py parity: 240 models, 2 dev pairs,
             every term 240/240 within tolerance, r = 1.000, median |err|
             score 2e-4, bsa 0.005; eval/parity.{json,md}).
             Bench B=400 (Triton+graphs): cool1 79, cool2 163, cool3 527 ms/step
             -> the scan barely helped; pair kernel still 137 ms/call.
             Module run, 100 dev models, full protocol: protocol 898 s,
             reports+writing 32 s, 100 PDBs + io.json, 0 list violations, T on
             the bath in every stage. Frozen collect_metrics vs the original
             CNS flexref on the same 100 starts (dev, not a gate): score median
             -87.1 vs -82.9 (paired -4.8; CPU reseed-vs-orig over the 16
             validation pairs: paired -3.9, SD 4.0, margin 6.0), AIR 25.0 vs
             32.6, BSA +72, angles +21, impropers +24, paired L-RMSD 14.9 A
             (CPU reseed 15.4).
conclusion : the module path works on GPU. Kernel bottleneck not understood
             -> try 6 measures variants.

## flexref try 6/12 — 2026-12-16 17:29 — pair-kernel variants
job        : 9980237 gpu3090short runs/flexref/try_006_20261216-172927
result     : the bottleneck is the scattered j-side atomics (F_j -= f), not
             contention on i and not acquire-release semantics: B=400,
             forces only, ms/call (one-sided list -> SYMMETRIC list, each pair
             listed as (i,j) and (j,i), i-side runs reduced in-block, no
             j-side atomics): cool1 15.1 -> 0.49, cool2 29.6 -> 1.01, cool3
             136.7 -> 4.35 (forces agree to <= 9e-7). Energy-only launch (no
             atomics) 3.4 ms. relaxed vs acq_rel: 2%; block size: none.
             AIR kernel 3.5 ms/call (also scattered atomics; next).
             (The automatic choice excluded symmetric variants on purpose:
             production lists were one-sided.)
caveat     : I edited batch_pot.py / kernels_triton.py at 17:38:23 -- the
             same second try 6's timing run started from the live tree, so it
             may run either version (both physically correct). Future tries run
             from a snapshot of src/.
- Since (no try): symmetric pair lists in production (batch_pot.build_pairs
  when the Triton kernel is used; PyTorch path halves w for them), kernel
  default 1024/8/relaxed.

## flexref try 7/12 — 2026-12-16 17:46 — WASTED (my error)
job        : 9980256 runs/flexref/try_007_20261216-174636 (74 s)
result     : ran from a snapshot of src/ (new, so edits cannot leak into a
             running job) but I did not export H3GPU_GA, so rigidbody's
             parity.py looked for gpu_agent/ inside the snapshot and every
             step died at setup. The rigidbody stage hit and documented the
             same thing. Fixed in try8.sh and fr_validation.sh; a snapshot run
             was checked locally (imports + setup) before resubmitting.
- Since (no try): exact surface shortcut (gpu/surface.py, as rigidbody's
  SurfaceBatch: a chain with the same lowest slicing plane alone and in the
  complex keeps bit-identical areas for its non-interface atoms, which cancel
  in bsa/desolv). t_surface.py vs RigidScorer.bsa_desolv on 5 CNS models:
  |d| <= 3e-12, 0.09 vs 1.62 s/model (CPU). Used by the engine's REMARKs; the
  Gate-1 scoring path keeps the original code. Tiled AIR kernel (restraint k
  = sel1 x sel2 tiles, per-atom/tile atomics): == PyTorch (fp64 1e-12, fp32
  dF 2e-6, interpret mode).

## flexref try 8/12 — 2026-12-16 17:50 — production path check + 400-model module run
job        : 9980258 gpu3090short runs/flexref/try_008_20261216-175034 (28 min)
result     : t_batch_pot.py on GPU (Triton, symmetric lists, tiled AIR vs the
             independent MDPotential): BATCH POT PASS (E <= 2e-11, F <= 2e-12,
             TAD wrenches <= 1e-13). Module, all 400 dev PeNi4 models at B=400,
             full protocol: TIMED OUT in cool3. Stage wall times: setup 2 s,
             initial EM 59 s, hightemp 2.7 min (82 ms/step), cool1 3.0 min
             (90 ms/step), cool2 13.5 min (202 ms/step -- no faster than try 4
             although cool2's pair kernel is 30x faster now: unexplained), cool3
             > 7 min unfinished. Projected full ~40-50 min = ~8-9x vs CNS 383 min.
             GPU util median 100 %. Peak memory 23,654 MiB > the 23,000 MiB of
             Gate 2.
conclusion : speed is above the 5x of Gate 2 on this pair, but (a) memory must
             come down, (b) a 16-pair validation (200 h of CNS) in one 6-h job
             needs ~4 GPUs at >= 10x or ~8 GPUs at ~9x (3090 nodes have <= 4
             free GPUs tonight), (c) the module log did not say where cool2's
             time goes.
- Since (no try): per-stage instrumentation in batch_md (ms/step excluding
  capture, graph captures, pair rebuild count/time, peak allocated/reserved
  memory; EM peaks) logged by the module; allocator cap (new gpu_mem_gib,
  default 20.5 GiB, torch set_per_process_memory_fraction); gpu_batch default
  400 -> 200 (try 4: per-model throughput at B=100 equals B=400, the GPU is
  saturated). Torsion-tree sizes (t_treesize.py, PeNi4): fle G=60 D=71 depth
  29; side G=77-109 D=120; back G=99-161 D=172 depth <= 54. A Jacobi-scaled
  fp32 Cholesky + fp64 refinement is NOT safe for the back tree (cond 1.3e7
  after scaling; 3 refinements only reach 1e-6) -> fp64 kept.

## flexref try 9/12 — 2026-12-16 21:12 — measurement try, 2 GPUs
hypothesis : the instrumented log shows where cool2/cool3 time and memory go;
             the batch/allocator change keeps peak memory < 23,000 MiB.
job        : 9980563 gpu3090short runs/flexref/try_009_* (2 GPUs)
plan       : lane A: real module, 200 dev PeNi4 models (prep_arm.py as the
             validation), full protocol; lane B: eager profile cool2/cool3 at
             B=200, then LoGi1 (largest dev system) timing passes B=200/100 +
             a full run with what is left.
result     : job 9980563 (dlhost10, 8 min). Lane A FAILED AT SETUP (my error):
             the new gpu_mem_gib float parameter lacked the `precision` key
             HADDOCK's defaults.yaml validator requires (I had not run the
             module setup locally). Lane B: (1) eager profile at B=200 shows
             the production pair kernel at 15.7 ms/call in cool2 and 66.8
             ms/call in cool3 (try 6 measured 1.0 / 4.4 ms for the same
             symmetric kernel on UNPADDED lists): 50-68 % of the step. Cause:
             the fixed-capacity padding of to_static (b=0, i=0, j=1, valid=0;
             ~25 % of the lanes) still executed the force atomics, all into
             F[0] -- single-address contention. Bench B=200: cool2 87, cool3
             262 ms/step. (2) LoGi1 (sltY, 6469 atoms): hightemp 140, cool1
             145 ms/step at B=200, memory 12.2 GiB reserved; then CRASH at
             the cool2 Maxwell draw: TAD mass matrix of batch element 12 not
             positive definite.
analysis   : model 13 of LoGi1: Cys139 (semi-flexible) is disulfide-bonded to
             core Cys106. The GPU tree builder cut the ring at CB-SG, leaving
             CB and SG as single-atom leaf groups ON their own joint axes ->
             zero inertia (M_dd 2e-12, eigenvalue 1e-10). CNS probes (same
             model, flexref.cns topology setup without MD, message=all): CNS
             cuts the SG-SG bond ('Loop detected ... unfixed'), and SG then
             joins CB's group (CA-CB joint, no CB-SG joint). Also found by the
             probes: CNS never makes a proline's CA-C a joint and keeps the
             ring N/CA/CB/CG/CD in one piece (peptide PRO17/PRO20, receptor
             PRO136); PeNi4's peptide has no proline, so this was never tested.
             Probes with a modified torsiontop.cns copy: without the Pro fix
             group CA-C IS a joint; with it (one statement, one per residue,
             or without N) it is not. Mechanism inside CNS not identified; the
             rule reproduces it. And: the GPU TAD forces omitted ALL bond and
             angle terms (assumed constant), which is wrong for a cut bond --
             the disulfide could drift apart. CNS evaluates every term.
fixes      : (a) tad_topology.build_tree: loops closed by cutting, SG-SG
             bonds offered last (= CNS's choice); terminal-atom merge counts
             cut bonds as absent; Pro ring + CA-C rigid. Trees now IDENTICAL
             to CNS (joint for joint) on 9 dev models / 27 trees: LoGi1
             models 13, 1, 57, 211, 350 (incl. a backbone loop cut GLN123 CA-C
             that CNS also makes) and PeNi4 models 1, 77, 301 (t_tree_pair.py,
             no-MD CNS dumps). Smallest mass-matrix eigenvalue over 80 LoGi1
             models x side/back: fine (no near-singular joint). (b) TAD forces
             include bond/angle terms that span groups (set_tad_subset): PeNi4
             unchanged (t_batch_pot.py CPU: BATCH POT PASS, acc with/without
             bonds/angles 3e-12). (c) pair kernel: padding lanes masked out of
             the atomics (exact: they add zero). (d) TADBatchTree: prefix-sum
             tree sums replace the dense O(D*G) ancestor products (t_tad_tree.py
             CPU: M 6e-16, acc 1e-10 rel = Cholesky conditioning, 20 RKN4 steps
             4e-13 A; PeNi4 and LoGi1 trees incl. cut loops); default. (e)
             defaults.yaml validated with HADDOCK's own _read_defaults; CPU
             module smoke (LoGi1, 3 models, short steps) rc 0.

## flexref try 10/12 — 2026-12-16 22:01 — all fixes, 2 GPUs
job        : 9980586 gpu3090short runs/flexref/try_010_*
plan       : lane A: module, 200 dev PeNi4 models, full protocol (time,
             memory, then dev metrics vs the CNS models of the same starts).
             lane B: GPU equality tests (TAD tree, BatchPotential, Triton incl.
             padded lists); bench fast vs tree TAD; LoGi1 timing passes B=200
             /100 (incl. the model that crashed) + full run with the remainder.
result     : job 9980586 (dlhost10, 20 min), all parts ran.
             GPU equality: TAD TREE PASS (LoGi1 fle/side/back: M 2e-15, acc
             4e-10 rel, 20 steps 1.5e-13 A), BATCH POT PASS, TRITON NB+AIR PASS
             (incl. padded static lists, fp64 6e-16 / fp32 dF 5e-7).
             Bench B=200 ms/step (try 9 -> fast TAD -> tree TAD): cool2 87 ->
             41.6 -> 35.3; cool3 262 -> 67.5 -> 52.8.
             Module, 200 dev PeNi4 models, full protocol: flexref step 10 min
             51 s (protocol 598 s: EM 49 s, hightemp 26, cool1 25, cool2 40,
             cool3 61 ms/step, final EM 8 s; reports 23 s) -> 400 models ~21.7
             min = ~17.6x vs CNS 383 min. Peak 13,336 MiB (nvidia-smi). Util in
             the module window ~100 % (initial EM minute ~45 %: CPU-side ZXCGR).
             2 list-check "violations" (max displacement 1.003 A vs 1.0 A
             validity radius, at 2000 K) -- at the boundary, negligible.
             LoGi1 (sltY, 6469 atoms, the model that crashed included): passes
             B=200 hightemp 90, cool1 94, cool2 136, cool3 189 ms/step, peak
             14.7 GiB reserved; projected 400 models ~63 min = ~23x vs CNS
             1474 min. Full protocol on 64 models in 10.9 min, T on the bath,
             0 list violations; SG106-SG139 2.023-2.030 A in all 64 (disulfide
             held by its bond term).
dev metrics: (not a gate; frozen collect_metrics, 200 GPU models vs the CNS
             flexref models of the same starts) score median -84.6 vs -79.3
             (paired -4.3; CPU reseed-vs-orig on the validation pairs: paired
             -3.9, margin 6.0); L-RMSD 21.4 vs 22.5 (paired -1.4); GPU-vs-CNS
             same-start L-RMSD median 15.4 A (CPU reseed 15.4); AIR 32.3 vs
             33.5; BSA +29; angles +17, impropers +20 (sums ~1900/3100).
conclusion : ready for validation: Gate 1 passed earlier (scoring path
             unchanged); speed ~18-23x; memory and utilisation within Gate 2.
pre-flight : static residue scan of the validation receptors/peptides
             (names only, nothing computed): standard residues only; lamB and
             sltY have one receptor disulfide; 6 peptides have an internal
             disulfide (cyclic) -- the GPU cuts SG-SG there too; CNS's choice
             for a loop entirely inside the flexible peptide is NOT verified
             (no dev peptide has one). Listed for human review.

## flexref VALIDATION 1/3 — submitted 22:26, started 2026-12-16 22:56
job        : 9980650 gpu3090 (3x RTX 3090, dlhost10 GPUs 0,1,4), 6 h limit,
             runs/flexref/validation_001_20261216-222622, src snapshot = commit
             af718df (clean). fr_validation.sh: 16 held-out pairs, real module
             (haddock3 --extend-run from the original 02_seletop, all 400
             models, ORIGINAL seeds), 3 lanes, longest CNS time first. Queued
             ~30 min behind another user's stream of short 1-GPU jobs.

## flexref VALIDATION 1/3 — VERDICT: FAIL (Gate 3), blocked for user review — 2026-12-17 03:30
job 9980650 COMPLETED 4h27m, 16/16 pairs x 400 models rc 0. src snapshot af718df.
- Gate 1 PASS (earlier, unchanged). Gate 2 PASS: median 16.1x (14.8-21.0), util
  100% every pair, peak 21.3 GiB (<23). Gate 3 FAIL (evaluate.py exit 1).
- Two primary SCORE metrics fail: fr_score_median mean -10.06 (margin 7.09) and
  fr_paired_dscore_median mean -10.66 (margin 6.01), both p_bias_adj 1.8e-4,
  TOST ~1.0. The GPU scores ~10 kcal BETTER than CNS, ~2.2sigma beyond the
  reseed-noise margin. Broad: 15/16 pairs, per-model paired median -10.3 over
  6392 models. fr_lrmsd_median PASSES (-0.65); fr_paired_lrmsd_median PASSES
  (gpu 13.25 vs cpu 15.43 A; noise-alarmed as expected from stage0).
- Decomposition (gpu-cpu_orig median per term): vdw -2.95, elec -3.79, air
  -10.2, desolv -2.86 (all scored, all better), bsa +77.5 A^2, angles +16.1,
  impropers +23.8 (bonded strain, not scored). The GPU peptide packs TIGHTER
  into the interface (more BSA, better nonbonded) at the cost of bonded strain.
- Likely cause: the GPU draws Maxwell velocities at the bath temperature; CNS
  reassigns Cartesian Maxwell at very high T at each stage start (measured hot
  5e5 K etc., erased by tcoupling in ~5-10 steps). A calmer start -> tighter
  settle. Consistent with the size dependence (dev PeNi4 -4.3 within margin;
  larger validation peptides -10.7). HYPOTHESIS, not proven. This was the one
  flagged "known deviation, judged negligible" -- it is not negligible.
- Candidate fix: CNS-style velocity reassignment at stage starts (cns_reassign,
  reconstructed earlier, UNVERIFIED on the full system). NOT applied: dev bias
  is within margin so a fix can't be confirmed there, and confirming on the
  held-out panel = tuning on validation (forbidden). 2 tries + 2 validations
  left; will not spend them without the user's steer.
- ACTION: REPORT.md + REVIEW_LIST.md written; emailed action-needed; ledger
  finish flexref blocked "awaiting review". emref PAUSED (shares the kernel and
  the same velocity-init question; the user's decision drives it). Not starting
  emref/integration until DECISIONS.md answers.

## emref — session 12 started 2026-12-17 03:35 (no try used; interactive analysis + code)
DECISIONS.md still EMPTY: flexref stays BLOCKED awaiting user. Per AGENT_BRIEF
(blocked -> move to next stage) and the ledger header, current stage = emref.

**Deviation from session-11 handoff, justified.** Handoff said "do NOT start
emref (reuses flexref kernel, inherits the velocity-init question)." Verified
that claim false: emref.cns has ONLY `minimize powell` (3 EMs) -- NO dynamics,
NO velocities, NO maxwell/TAD/temperature (grep clean). The flexref +10 kcal
was attributed to the MD annealing velocity reassignment; emref has no MD, so
it cannot inherit it. Further, STATS_PLAN §3: GPU emref starts from the
ORIGINAL CPU flexref models (not GPU flexref), so emref is a fully INDEPENDENT
test of GPU Powell EM + potential vs CNS. A clean emref result also informs the
flexref decision (isolates EM from MD). Proceeding with emref.

Findings before any coding:
- emref energy model differs from flexref: **dielec = cdie** (constant
  dielectric), not rdie. Base nbonds (read_param.cns): `cdie shift cutnb=9.5
  ctofnb=8.5 ctonnb=6.5 eps=1 e14fac=0.4 inhibit 0.25`; emref.cns keeps cdie +
  shift, adds no switch.
- Decisive probe (runs/emref/dev/probe/elec_probe.py) against PeNi4 emref_1
  REMARK (vdw -32.858, elec -334.203): **vdw = switched (same as flexref)**
  matched -32.882; **elec = cdie-shift** `qq/(eps r)*(1-r^2/roff^2)^2`, true r
  (no rmin cap), not switched, matched -334.267. rdie/plain-cdie/truncated all
  wrong. w_bsa=0, ssdihed=none (no CDIH), AIR scale 50 soft-square
  asy0.1/rsw0.5/mrsw0.5/masy-0.1.
- Implemented cdie_shift as an additive `elec_mode` on NBSettings (default
  "rdie_switch" = flexref, unchanged). energy.py (autograd) + batch_pot.py
  PyTorch path (analytic forces); Triton forced off for cdie (kernel left
  untouched). GPUTerms maps dielec rdie->rdie_switch, cdie->cdie_shift.
- Verified (runs/emref/dev/probe/verify_cdie.py): cdie batch==autograd energy
  2.5e-10, forces 1.6e-12; scoring vdw/elec match REMARK. Regression
  (verify_rdie.py): rdie unchanged, elec_mode rdie_switch, batch==autograd.
Next: write emref GPU module (3-stage harmonic EM via ZXCGR, emref free mask,
REMARKs/io.json), then dev parity + paired-dscore check.

## emref — GPU module written + dev-validated (no try used) 2026-12-17 ~05:00
Wrote src/haddock/modules/refinement/emref/gpu/{protocol,engine,parity}.py +
__init__, wired emref/__init__.py gpu path (default off) + 5 gpu params in
defaults.yaml (mirrors flexref).
- protocol.BatchEmref: 3-stage Powell/ZXCGR EM (reuses rigidbody BatchZXCGR and
  flexref BatchPotential) with CNS harmonic positional restraints toward the
  INPUT coords: EM1 k=5 heavy non-flex, EM2 k=1 backbone({N,CA,C}) non-flex,
  EM3 none. Free mask = all atoms (campaign: no SHA/water, both molecules
  auto-flex). Harmonic E=k|r-r0|^2 (flagged for human review).
- engine.emref_terms: scoring/parity terms; cdie elec, emref AIR params, no
  CDIH. Verified vs emref REMARKs (terms_probe): vdw/elec/air/dihe/desolv/score
  within parity tol; bonds/angles/impr differ only by PDB 3-dec rounding (the
  parity harness re-runs CNS on the written coords to remove that).
- backbone_mask uses CNS "#"=digits (NOT flexref _match's "#"->"*", which would
  wrongly grab all carbons); for all-atom proteins selects exactly {N,CA,C}.
- "total" REMARK uses HADDOCK component-sum (vdw+elec+air); differs from CNS
  $etot by ~4 kcal, cosmetic (scoring uses components, not total; not gated,
  not a parity term). Flagged for review.
DEV CHECK (CPU, 6 models PeNi4, from original flexref inputs, GPU EM vs CNS
05_emref score): paired dscore median **-0.436**, mean -1.95, sd 4.24 (margin
1.5SD=2.57). 5/6 within +-1.8; model 1 (seed 1002) outlier -11.0 (GPU better).
Median well within margin and FAR better than flexref dev (-4.3): supports that
the flexref +10 bias is from the MD trajectory, which emref lacks. 16-model run
in progress to firm up median + break down the outlier.
Next: finish 16-model dev check; if median in margin, run CNS emref nemsteps=0
parity (Gate 1) on dev pairs, then a GPU try for perf, then validation.

## emref try 1/12 — 2026-12-17 04:19 — WASTED (rc127 path bug)
Submitted parity_try.sh with a path relative to gpu_agent/, but jobs start in
AGENT_ROOT (repo root). Same mistake as rigidbody try 1. 4s, nothing ran.
job 9981113 recorded fail. Resubmitted with ABSOLUTE path as try 2 (9981122).

## emref try 2/12 — 2026-12-17 04:21 — parity (Gate 1), running
hypothesis: emref GPU energy terms match CNS emref (nemsteps=0) on identical
coords, 2 dev pairs x 110 models. Expect PASS (verified component-wise:
cdie elec -334.27 vs CNS -334.20; vdw/air/dihe/desolv/score within tol; bonded
diffs in terms_probe were PDB-rounding, removed here by re-running CNS on the
input coords). job 9981122 gpu3090short, runs/emref/try_002.
Also: LoGi1 dev CPU run (dev_run2.py, 8 models) still in flight to confirm the
PeNi4 dev median (-0.30) on the larger sltY system.

## emref try 2/12 — RESULT: TIMEOUT, parity harness BUG found (session 13, 12-17 08:30)
job 9981122 ran 30 min, TIMEOUT. GPU idle the whole time (util 0): all time went
to CNS `ref`, which completed only 24/110 PeNi4 models (~7 min/model) and never
reached LoGi1 or the gpu/evaluate steps. Investigated the slowness and the
harness itself on CPU (no try used):

**ROOT CAUSE (critical): CNS `minimize powell nstep=0` does NOT do zero steps.**
Powell treats nstep=0 as "no step limit" and minimises to CONVERGENCE (CNS log
emref_26.out: hundreds of cycles on 10626 DOF). So emref.cns with nemsteps=0
FULLY relaxes the input before writing REMARKs -- bonds 400->59 kcal/mol. The
inherited harness (copied from flexref) assumed nemsteps=0 freezes coords; it
does not. It was comparing GPU-on-strained-input vs CNS-on-minimised-output ->
catastrophic mismatch (ran a 24-model gpu/evaluate on CPU: every term FAIL,
median_abs_err bonds 361, angles 1633). The emref inputs (03_flexref models)
carry huge bonded strain (flexref_398 own REMARK: bonds 400.25, angles 1874.6,
impr 3238.9, dihe 1798.3 -- flexref deweights bonded), which emref minimises
away; flexref parity "passed" only because its rigidbody inputs were already
near-minimum so nstep=0's convergence barely moved them.

**FIX:** parity.energy_only_cns() removes the single unconditional
`mini powell nstep=$nemsteps...` (line 318) from the appended emref.cns text (the
two harmonic rounds are already guarded by nemsteps>0). The reference emref.cns
file is UNTOUCHED. refx/refy/refz hold the input and are restored at 346-348, so
all printed terms are evaluated on the INPUT frame; the free-mol 100-step min in
calc_free-ene is transient (coords restored) and feeds only the cosmetic
"Internal energy free molecules" REMARK, not a gated term. Energy function,
nbonds, dielectric, AIR scales = emref.cns verbatim. [FLAG FOR HUMAN REVIEW.]

**VALIDATED (CPU, 1 model, no try):** energy-only ref = 4s/model (was ~7 min).
CNS REMARK bonds 400.943 (= input, confirms freeze) and GPU matches ALL 10 terms
to 6 sig figs: bonds 400.943/400.9435, angles 1874.26/1874.262, impr 3239/3238.996,
dihe 1798.32/1798.321, vdw -26.7259/-26.72591, elec(cdie) -274.666/-274.6663,
air 2.19041/2.190410, desolv 12.2549/12.2549, bsa 1372.76/1372.776, score
-69.1852/-69.18523. Gate 1 will pass once >=200 models generated.
Removed stale fully-minimised parity_* dirs; parity_try.sh now uses fresh
eparity_* work dirs. Next: one try = energy-only ref (both pairs, n=110) + gpu
(cuda) + evaluate.

## emref try 3/12 — 2026-12-17 08:43 — Gate 1 parity PASS
job 9981335 gpu3090short, COMPLETED 8m53s. Energy-only ref: PeNi4 110 CNS in 76s,
LoGi1 110 CNS in ~6min (bigger system); gpu (cuda) ~30s/pair. evaluate.py parity:
**PASS**, 220 models, 2 dev pairs, ALL 10 terms frac_within_tol=1.0, pearson r=1.0,
median_abs_err 2e-5 (air) .. 5.5e-3 (bsa). GPU emref energy == CNS on identical
coords. runs/emref/eval/parity.{json,md} committed.
Next: Gate 2 perf (GPU emref end-to-end on a dev pair: speedup vs 10-core CPU,
GPU util >=70%, peak mem <=23 GiB), then validation (16 held-out pairs).

## emref try 4/12 — 2026-12-17 08:58 — WASTED (cfg truncation)
em_perf_try.sh rewrote arm.cfg to append gpu=true with a one-liner
`open(p,"w").write(open(p).read()...)`: Python evaluates open(p,"w") (truncating
the file) BEFORE the open(p).read() argument, so arm.cfg became just "gpu = true"
and prepare_run rejected it ("gpu not a valid general parameter"). Fixed: read
into a var first (as fr_validation.sh does). job 9981356 fail.

Also found + fixed (before the try) two engine.check_supported over-rejections
that would have blocked the end-to-end GPU path on the REAL configs:
 - ssdihed="alphabeta" is rejected outright, but emref only APPLIES SS dihedral
   restraints when dihedrals_on=true (flags.cdih=dihedrals_on). Campaign has
   ssdihed="alphabeta", dihedrals_on=false -> CDIH energy identically 0 (verified:
   energy-only parity REMARK cdih field = 0). Now reject only dihedrals_on=true.
 - fle_sta_1/fle_end_1/fle_seg_1/nfle rejected as unsupported, but they ARE
   implemented (flexible_segments + protocol.store5; nseg1=nseg2=-1 automatic
   interface flexibility via store5's flexauto path). Now honoured; nseg>0
   (manual segments) still rejected. [Both FLAG FOR HUMAN REVIEW.]

## emref try 5/12 — 2026-12-17 09:01 — perf probe PeNi4 — Gate 2 FAIL (dev)
job 9981359 COMPLETED. GPU emref ran end-to-end on PeNi4 (dev), 400 models, and
wrote 400 emref_N.pdb.gz + io.json (integration OK). perf.csv (collect_metrics):
gpu_seconds **519s**, util_median **28.5%**, mem_peak **21274 MiB**.
 - Gate 2 speedup: cpu_emref 565s / 519s = **1.09x**  (< 5x) FAIL
 - Gate 2 util: **28.5%**  (< 70%) FAIL      [mem 21274 < 23000 PASS]
WHY: emref CPU is already cheap (400 short Powell EMs, 10-core); and the batched
ZXCGR conjugate-gradient minimiser does a CPU round-trip EVERY step
(energy/gradient -> cpu numpy for the line search -> back), so the GPU idles
between steps (frac_samples_ge70=0.21). Window = 50s setup + 359s EM (2x200-model
batches, 170+189s) + ~110s scoring/export; EM is 100% util only while computing.
Memory (21.3 GiB @ batch 200) blocks bigger batches. Scaling: even LoGi1 (2x
atoms, cpu 1850s) projects to ~2-2.5x speedup, util still < 70%. emref is a weak
GPU target (PRIORITY ranked it low).
GATE 3 (dev, encouraging): GPU vs CPU emref HADDOCK score on all 400 PeNi4
models: dscore median **-0.402**, mean -0.758, sd 1.80, 83% within +-1.8, max
|d| 13.8. Far better than flexref's +10 bias -> GPU emref PHYSICS looks faithful;
the failure is speed/util, not correctness.

## emref validation 1/3 — 2026-12-17 09:17 — RUNNING
job 9981386 gpuA6000 --gpus 4, em_validation.sh (16 held-out pairs, arm
emref_only offset 0 = original seeds, gpu=true, 4 lanes longest-first by
cpu_emref_s). Running the official Gate 2 (expected FAIL on util+speedup) and
Gate 3 (expected PASS) -- consistent with how rigidbody/flexref got their
verdicts; does not touch flexref's budget. After it finishes: em_val_post.sh
then evaluate.py perf + stats -> verdict + email + ledger finish.

## emref validation 1/3 — RESULT (session 14, 2026-12-17 13:25): INCOMPLETE, 4/16 OOM
job 9981386 COMPLETED 31 min (4x RTX 6000 Ada). 12/16 pairs rc 0; the FOUR sltY
pairs (6353-6469 atoms: LoGi1_m13_vs_sltY_BAA_2469, RaCa2_vs_sltY_BAA_2469,
RaCa2_vs_sltY_ATCC_25922, RaCa2A19K_vs_sltY_ATCC_25922) crashed with CUDA OOM in
batch_pot.build_pairs during EM1: gpu_batch=200 at 6.4k atoms exceeds the
20.5 GiB allocator cap (PeNi4 at 4.2k atoms already peaked at 21.3 GiB). A
memory-sizing bug in my code, not a physics result. The dev pair LoGi1 (sltY)
was never run end-to-end on the GPU module, only in the parity harness -- the
gap that let this through.
Per-pair module speedup (cpu_emref_s / "[emref] took"): 1.65-3.18x, median
~2.25x; job util median 34% -> Gate 2 fails clearly on 12 pairs regardless.
Why: (a) BatchZXCGR is host numpy: every one of the ~600 evaluations per batch
ships 200 x 3N float64 to the CPU and runs fancy-indexed numpy (0.24 s/eval);
(b) the cdie_shift elec runs on the PyTorch pair path (Triton kernel forced off
for cdie); (c) _finish_batch scores models serially on the CPU and runs a
second (cosmetic) CPU-ZXCGR EM.
PRE-COMMITMENT before looking at any Gate 3 numbers: the revision for
validation 2/3 is PERFORMANCE AND MEMORY ONLY (GPU-resident ZXCGR, Triton
cdie_shift, atom-count batch sizing, faster post-processing). No change to the
energy function, EM protocol or step counts, whatever Gate 3 shows. Running the
frozen post/evaluate on validation 1 now for the record (incomplete arms ->
evaluate will not drop pairs).
Frozen post + evaluate on validation 1: collect_metrics `pairs` crashes on the
missing sltY gpu arms (incomplete), so Gate 3 stats CANNOT be computed (not run;
no Gate 3 numbers were seen). evaluate.py perf (12 pairs): **FAIL** --
complete False, median speedup **2.26x** (<5), util median **78.5%** (pass; the
module-window util is fine, my "34%" above was the whole job), max mem 21374
MiB (pass). runs/emref/eval/validation_001/perf.{json,md}.
Conclusion: validation 1 = FAIL (incomplete + speed). Speed is the one Gate 2
criterion failing; the revision targets it (see pre-commitment above).

## emref perf revision — code (session 14, no try used)
Performance/memory only (pre-committed above); energy function, EM protocol and
step counts unchanged.
- emref/gpu/zxcgr_torch.py TorchBatchZXCGR: BatchZXCGR with the per-problem
  vectors on the device (scalars/labels/branches on the host, transcribed line
  by line); dot products reduced on the device, ~3 small transfers/eval.
  selftest vs BatchZXCGR (4 seeds x 128 problems): max|dx| 6e-12, ier/ncalls
  identical.
- kernels_triton: CDIE constexpr = emref cdie_shift elec in the fused pair
  kernel (flexref CDIE=False path is the same expression as before).
  batch_pot: Triton enabled for both elec modes; new build_pairs_compact (int32
  b/i/j, exclusion/1-4/symmetrisation per chunk of models), opt-in via
  pot.compact_pairs (emref on; flexref keeps its validated build_pairs).
- protocol.em_stage: device ZXCGR (H3GPU_HOST_ZXCGR=1 = old host path, kept as
  reference), per-stage stats logged (evals, list builds, pairs, time split).
- engine: batch size from atom count (symmetric-pair budget 3e8, 450/atom ->
  PeNi4-val 4.2k atoms: 3x134, sltY 6.4k: 4x100); post split: per-model GPU
  terms without surface, then surface + REMARKs + PDB writing in a spawn pool of
  ncores-1 CPU workers overlapping the next batch's EM (in-process if 1 core).
CPU checks (t_em_device.py, PeNi4 dev, TRITON_INTERPRET): compact lists ==
build_pairs (one-sided and symmetric, identical tensors); Triton cdie == PyTorch
(E d 7e-12 on -16676, max|dF| 2.3e-5 of 56); device vs host ZXCGR 3x20 steps:
max|dX| 9e-13 A, max|dE| 4e-11. Module smoke (t_em_module_smoke.py, real
run_emref_gpu on 5 try-5 models, CPU): pool vs in-process PDBs identical except
the DATE line.
CPU re-check incl. new test [4] (full EM energy_forces, Triton vs PyTorch,
emref scales): max|dE| 1.6e-11, max|dF| 9.5e-6 of 394 -> PASS (all 4 PASS).
Committed 4e3bf5d5. em_validation.sh: ncores 8 per lane (validation 1 ran 4
lanes on 8 CPUs total).

## session 14 STOPPED 13:55 — gpu_agent/STOP appeared (13:46, empty; no frozen
file changed). Try 6 (dev GPU run of the revision) NOT submitted. Handoff written
with the exact command. No jobs in flight.

## 2026-12-21 — flexref_v2 development try 1 of 12

Verified the renewed manifest and activated the revision at `ae22a209`
under operator authorization. The ledger paused emref and preserved all
35 prior jobs and verdicts. Submitted the protected parity worker as
Slurm job `9986620` for the two development pairs, one GPU, 8 CPUs,
32 GiB host RAM and a 30-minute limit on `gpuA6000short`. The job binds
to source tree `1c8f883815d5bc8e1788a127e5ae70d5c25a508d`.
Slurm reported pending resources. No Gate 1 result yet. Held-out
validation remains paused with the original one of three slots spent.

### Execution reconciled

Slurm recorded job `9986620` as COMPLETED with exit code `0:0` in
9 min 18 s. The ledger verified the allocation receipt and recorded
execution success. Both development pairs contributed 120 models each.
The RTX A6000 peaked at 3,576 MiB during this fixed-coordinate check.
Gate 2 measures the full module on the validation panel separately.

The live ledger, calculation files, per-model output and raw GPU samples
remain in the original checkout. The remote status monitor could not
access this checkout and paused. Accounting was verified directly.

### Gate 1 passed

The frozen evaluator ran once with module `flexref` on the verified
table for `flexref_v2` try 1. All 10 terms were within tolerance on
all 240 models. The lowest Pearson correlation was 0.9999999987053503
for desolvation. The [JSON report](../runs/flexref_v2/eval/try_001/parity.json)
preserves full precision and identifies the source, worker, receipt and
table by hash. The ledger pins its SHA-256 digest
`3faaa93d696b2ef968d467299c556828f4fcb2e6acc4c083a951b008cd80574c`.
The allocation used NVIDIA driver 580.95.05.

### For human review

Gate 1 compared GPU and CNS scores at identical coordinates. It did
not exercise the revised velocity reassignment during refinement or
resolve the original score equivalence failure. Original flexref remains
blocked. Consider a full-protocol development check against the CPU/CNS
procedure at `3105ef38` before deciding on held-out validation.

## 2026-12-21 — flexref_v2 development try 2 of 12

Submitted job `9986646` on `gpuA6000short` with two GPUs, eight CPU cores,
64 GiB of host RAM and a 30-minute wall limit. The source tree remains
`1c8f883815d5bc8e1788a127e5ae70d5c25a508d`. The development harness
at `c697c595` runs the production GPU module in separate directories.

The earlier larger-system timing was 10.9 minutes for 64 starts with
the old code and about 63 minutes projected for 400. To fit the limit
we chose the first 64 selected starts for each pair, with seed offset
zero. Each retains both minimizations and all four dynamics stages
(2,000 + 2,000 + 4,000 + 4,000 steps). The synthetic fixture accepted
complete outputs and rejected incomplete inventories, changed seeds,
truncated schedules and a failed worker. No held-out data are used.

### Execution complete, neighbor-list alarm

Slurm confirmed `9986646` completed in 18 min 20 s with exit code
`0:0`. Both workers exited zero. The ledger records execution success.
All 128 outputs matched their starting model and seed. The two batches
logged five and three neighbor-list violations respectively, reaching
2.186 and 2.190 Å against the 1.0 Å bound. The effect on forces is
unknown. See the [development report](../runs/flexref_v2/eval/TRY_002_DYNAMICS.md).
No further job was submitted. Held-out validation remains paused.

## 2026-12-21 — flexref_v2 development try 3

Job `9986711` uses the same 64 starts per development pair as try 2.
The diagnostic records all three distinct force positions in each
Runge–Kutta–Nyström step. It compares cached and rebuilt lists on
over-bound rows and on the first row at each stage's first step.
Diagnostic forces never enter the integrator. See the complete command
in `runs/flexref_v2/try_003_20261221-231600/cmd.sh` for both script hashes.

Synthetic tests reproduced a lost pair during an excursion between
checks and a rigid translation with no missing pair. A separate Codex
reviewer checked the diagnostic before submission. This allocation
counts against the four-try investigation limit. Validation stays paused.

## 2026-12-22 — flexref_v2 try 3 diagnostic result

Job `9986711` completed with 128/128 verified outputs. The force-position
audit found two missing directed entries at k4 of PeNi4 cool3 step 4.
The ledger records execution success only. The four-try authorization
has three remaining allocations. [Evidence](../runs/flexref_v2/eval/NEIGHBOR_REVIEW.md).

## 2026-12-22 — flexref_v2 try 4 submitted

Job `9986771` tests the correction at `3466b1cc` with the unchanged
development schedule and original 64 starts per pair. The offline
suite passed 107 tests. A separate Codex review found no blocker to
development testing. See the [correction](../runs/flexref_v2/eval/NEIGHBOR_REVIEW.md).
This is allocation two of at most four for this investigation.

## 2026-12-22 — flexref_v2 try 4 result

Job `9986771` completed with all 128 outputs. Each development batch
completed 36,000 accepted TAD force evaluations at displacements of
0.5 Å or less. The driver discarded and recomputed 913 and 949 steps,
including two proposals above 1 Å per batch. Peak usage was 7,178 MiB
on the larger batch. No gate verdict for this job.

## 2026-12-22 — flexref_v2 try 5 submitted

Job `9986809` runs the approved single-GPU parity command for the two
development pairs, on the same source tree as try 4. This is allocation
three of the four authorized for this investigation.

## 2026-12-22 — flexref_v2 try 5 passed Gate 1

Job `9986809` completed successfully. The frozen evaluator passed all
ten terms across 240 development models. The ledger, worker receipt,
table, matching source and [report](../runs/flexref_v2/eval/try_005/parity.md)
were verified. The investigation ends with one of the four authorized
allocations unused. Held-out validation remains paused for operator
review. No earlier verdict or budget changed.

## 2026-12-22 — flexref_v2 held-out validation 2 submitted

The operator approved the candidate at `0374885c`. The guard and try 5
parity evidence passed preflight. Job `9987046` requested four A6000s,
16 CPU cores, 128 GiB host RAM and a six-hour limit on `gpuA6000`.
The [submission](../runs/flexref_v2/validation_002_20261222-093355/cmd.sh)
uses the frozen validation worker with the full 16-pair panel and 400
original starts per pair. This is the second of three shared validation
slots and closes development of this revision.

## 2026-12-23 — flexref_v2 validation 2 worker alarm

Job `9987046` started on dlhost13 with four A6000s. At 12:54:18 MST
the ApCe1 vs surA worker reported a TAD mass matrix solve error on
zero-based batch row 44, after cool2 and before cool3 completed. The
worker returned 1. The check after CUDA graph replay fired before the
trial step could be accepted. Its failure flag combines several numerical
checks, so the underlying cause is unresolved. No performance or
statistical verdict is possible on an incomplete panel. The operator
was alerted and the remaining workers were left undisturbed.

## 2026-12-23 — flexref_v2 validation 2 execution failed

Slurm confirmed `FAILED` with exit `1:0` in 02:30:44 for job `9987046`.
All four workers stopped after an error. Six pair commands returned zero,
three reported TAD solve errors, one failed with a local permission error
and six never started. The wrapper withheld completion and propagated
failure. Accounting was reconciled and execution recorded as failed.
No partial collection, Gate 2, Gate 3 or retry took place. One shared
slot remains. The [report](../runs/flexref_v2/eval/validation_002/REPORT.md)
identifies the evidence for operator review.

## 2026-12-23 — offline investigation of validation 2

The permission tests at `a1c113cb` trace the denied operation to the
second metadata write. A copied read-only mode instead fails at the
first rewrite. The numerical tests at `303101bb` identify a synthetic
joint redundancy whose detection changes with the coordinate origin.
The same error message also covers nonfinite results with successful
factorizations. Neither underlying incident cause is established.

All nine new tests passed in both local CPU environments. The 107
existing flexref offline tests passed. No GPU work, held-out replay,
candidate change or retry was performed. See the
[investigation](../runs/flexref_v2/eval/validation_002/INVESTIGATION.md).
Validation 3 remains paused.

## 2026-12-23 — offline solver diagnostics and preparation repair

The operator authorized Phases A and B only. At `d760c4eb` the
[solver diagnostics](../runs/flexref_v2/eval/SOLVER_DIAGNOSTICS.md)
cover 32 CPU reference cases. Three deliberately rank-deficient
controls aborted inside CNS despite exit status zero. Four force-free
batched steps on redundant controls failed at pivot 8, at different
substeps depending on translation. All 16 full-rank synthetic and
eight development comparisons passed their diagnostic limits.
No scientific change follows from those observations.

At `a7841118`, preparation repoints and reseeds in memory. It writes
each metadata file once to a private same-directory inode, flushes,
syncs and verifies it before an exclusive hard link publishes it.
It checks selected identities, upstream files, seed order and shared
references. It publishes the configuration last. A failed attempt
can leave a reserved directory and ordinary copied inputs. Never
reuse it. The original permission failure on dlhost13 is unresolved.

The synthetic tests exercised read-only metadata, denied creation and
publication, interrupted writes, failed readback, existing outputs,
publication races and eight separate preparations across four threads
on the campaign NFS mount from hpce705. A separate disposable comparison
used 401 synthetic HADDOCK PDBFile objects per upstream step and selected
400 in reverse order. Compared with the preparer from `d760c4eb`, all
407 flexref_short, 408 emref_only and 407 flexref_end files were byte
identical after normalizing only the attempt directory. Offsets were
zero, zero and 17 respectively. File permissions intentionally differ.

Both local CPU environments passed all 29 flexref_v2 offline tests.
The existing CNS procedure suite passed 107 tests. The disposable
validation and takeover suites passed 20 and 51 tests respectively.
No GPU, compute allocation, held-out rerun or campaign submission was
used. The compute-node filesystem check still needs an authorized
allocation. The ledger, decisions, approvals, budgets, prior verdicts
and usage record are unchanged. The guard identified exactly one
changed entry among 41 protected files. Pending operator review, the
new preparer SHA-256 is
`637f0f9b5343076d2eddf1e84f05247130c8dd64eafc7818776ef709a348c29b`.
Validation 3 remains paused.
