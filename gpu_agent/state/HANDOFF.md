# Handoff

Written 2026-12-16 ~16:50 (session 10). Stage: flexref (active, tries 3/12
before try 4, validations 0/3). stage0_baseline PASSED (session 9). rigidbody
FAILED (closed; reopen only if the user writes DECISIONS.md — empty so far).
Read state/PROGRESS.md from "## flexref — session 9" down for the full story.

## Where flexref stands
- The batched GPU flexref path exists and runs end to end on GPU:
  src/haddock/modules/refinement/flexref/gpu/ — batch_md.BatchFlexref (driver:
  initial EM -> hightemp -> cool1 -> cool2 -> cool3 -> final EM), batch_tad
  (torsion-angle dynamics, one tree per model), batch_pot (GPU pair lists,
  analytic forces for every term), kernels_triton (fused vdw+elec and AIR
  kernels, default on CUDA, H3GPU_NO_TRITON=1 disables), schedule.py (CNS SA
  schedule), ssdihed.py, em.py. Physics checks (all PASS, scripts in
  runs/flexref/eval/scripts/cnstad/): t_tree (trees == CNS), t_energy (1e-9),
  t_integ, t_thermostat, t_schedule, t_ssdihed (322/322 == CNS), t_em_cns /
  t_zx_em (EM vs CNS minimize powell), t_batch_tad, t_batch_pot (analytic
  forces vs autograd 3e-12), t_triton_nb (Triton vs PyTorch, interpret mode),
  t_graph_safe (CUDA-graph safety, static check on CPU).
- Speed (try 3, before Triton/graphs/analytic bonded): B=400 projected 85 min
  for PeNi4's 400 models; CNS took 383 min on 10 cores -> 4.5x. Gate 2 needs
  >= 5x per pair. BUT a 16-pair validation must fit 6 h: sum of CNS flexref
  time over the 16 validation pairs = 200 h -> one GPU needs >= 33x; with
  --gpus 4 in one job (one pair per GPU) ~9x. Decide after try 4's numbers.
- Physics at first sight equivalent (try 2, 32 models): bonded medians equal,
  score median -79.0 vs -82.6, T on the bath in every stage.
- Gate 1 (energies on the SAME coordinates, NOT dynamics): CNS references
  rescored locally into runs/flexref/dev/parity_PeNi4 (120 models done) and
  parity_LoGi1 (120, running/finished — check
  `ls runs/flexref/dev/parity_LoGi1/inputs | grep -c '^flexref_[0-9]*.pdb$'`
  and runs/flexref/dev/parity_LoGi1.ref.log). The GPU side runs in try 4
  (try4.sh step 2 writes <run>/parity_parity_*.csv). Then:
  concatenate the two CSVs (one header) into runs/flexref/eval/parity.csv and
  `python3 analysis/evaluate.py parity --stage flexref --parity runs/flexref/eval/parity.csv --out runs/flexref/eval`

## try 4 (planned/submitted this session)
runs/flexref/eval/scripts/try4.sh: (1) Triton vs PyTorch on GPU, (2) Gate-1
GPU scoring, (3) t_bench.py: B=400 one cycle of cool1/cool3, Triton on/off x
graphs on/off, ms/step + torch.profiler tables, EM ms/call, (4) try_dev.py
timed full run with the rest of the 27 min. Read slurm.out fully before the
next try. If graph capture fails again, the message names the op.

## Not built yet (needed before validation)
- Module wiring: GPU path behind a defaults.yaml parameter defaulting OFF,
  same file names / numbering / io.json / REMARK lines as the CNS module
  (brief §2). try_dev.py `write` has a REMARK writer prototype (total omits
  cdih — fix). io.json: decode/encode with jsonpickle as HADDOCK does.
- Validation driver: 16 pairs, original seletop, ORIGINAL seeds (STATS_PLAN
  §3 says so; note for the report: the GPU arm then shares cpu_orig's AIR
  random-removal partition, cpu_reseed does not).
- Known deviation: GPU draws Maxwell velocities at the bath at each stage
  start; CNS reassigns oddly (huge T transient erased in 5-10 steps).

## Exact next action
1. If try 4 is in flight: bin/wait_job.sh <id>; read slurm.out; record
   ledger job-result; PROGRESS entry.
2. Run evaluate.py parity (above); commit eval/parity.{json,md}.
3. Use the bench/profile to cut time further; then module wiring.

## In-flight jobs
- none at time of writing (try 4 to be submitted after the LoGi1 refs).
- local: CNS parity refs (nice 19, 1 core) may still be running:
  `pgrep -af "parity ref"` — started by this session, safe to let finish.
