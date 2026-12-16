# Handoff

Written by session 5 (2026-12-15 15:00-17:00). Stage: rigidbody (GPU engine
built, dev-pair checks in progress); stage0_baseline lanes still running.

## In-flight jobs
- stage0_baseline lanes on hpce705 (6 x 10 cores, 72 h limit, started
  2026-12-14 23:52): hpce705:2936431 2936490 2936557 2936620 2936700 2936768.
  At 16:46 Dec 15: all emref_only arms done; flexref_end done for ApCe1_vs_surA
  and TeRu4_p83_vs_malE_ATCC_25922 (0.9x original machine time). Estimated
  finish ~14:00 Dec 16, well inside 72 h. Check: `python3 bin/ledger.py
  local-state hpce705:<pgid>` (exit 3 = running), `runs/stage0_baseline/
  baseline_00N_*/lane_status.tsv`. Then do HANDOFF-of-session-3 step: collect
  cpu_orig/cpu_reseed metrics (flexref, emref, integration), commit under
  runs/stage0_baseline/eval/, email the step-5 noise table.
- rigidbody try 7: job 9977692 (gpu3090short), runs/rigidbody/try_007_*:
  t_gpu checks (fp64 nonbonded vs fp32 timing) + full HADDOCK runs of both dev
  pairs at gpu_slots 4096. Read: slurm.out, hrun_*/run/log ("[gpu]" lines),
  hrun_*/run/1_rigidbody/gpu_trace.tsv (phase:ier:ncalls), then
  `analysis/collect_metrics.py perf --pair P --run-dir <hrun>/run --job-dir
  <try dir> --module rigidbody --out <new csv>` (util median) and
  `runs/rigidbody/eval/scripts/compare_terms.py <orig io.json> <gpu io.json>`.

## Where rigidbody stands
- Gate 1 PASSED (try 2; runs/rigidbody/eval/parity.{json,md}).
- GPU engine: src/haddock/modules/sampling/rigidbody/gpu/
  protocol_gpu.py (DockSystem energies, Docker/DockPool driver, SurfaceBatch),
  zxcgr_batch.py, kernels_triton.py, engine.py (module glue), rigidbody param
  `gpu` (default false) in defaults.yaml + __init__.py.
- Verified on CPU (float64): batched ZXCGR = scalar reference call for call;
  energies/forces/torques = energy_ref; surfaces = solvation_ref (incl. exact
  shortcut, both cases); protocol phases 0-14 identical to protocol_ref, then
  textbook chaos (rounding differences grow 1e-15 -> 1e-3 over ~150 calls).
- Bugs found and fixed via dev-pair ensembles: (1) bestener chose on
  bsa/desolv too -- CNS does not (its $bsa/$desolv are zero); desolv median was
  shifted (KS p 1e-29). (2) float32 energies made ZXCGR end by failed line
  searches (ier 129) instead of converging; now AIR + nonbonded are float64
  (ier distribution matches float64 CPU).
- Try 4 (before fix 2): ensembles vs CPU on both dev pairs within KS noise
  (one p=.0035 for PeNi4 elec). Speed 37x / 72x. Util 14 % / 52 %.
- Try 5: overlapped two-pool driver -> util 45.5 % on PeNi4 (fp32 eval).
  fp64 eval should make docking GPU-bound (expected util >= 70 %): try 7 tells.

## Exact next actions
1. Read try 7 (above). Check: util median >= 70 % on both pairs (Gate 2 needs
   the 16-pair median), module times (need >= 5x; expect >> 5x), ier
   distribution in gpu_trace.tsv mostly 0 for phases >= 10, ensembles vs CPU
   (compare_terms.py) not worse than try 4.
2. If good: submit VALIDATION (one job does all 16 pairs, sequentially):
   `bin/submit_job.sh rigidbody validation gpuA6000 --gpus 1 --cpus 8 --mem 64G
   --hours 6 -- bash /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/
   rigidbody/eval/scripts/rb_validation.sh 4096`. Then per pair:
   collect_metrics models (gpu arm from <val dir>/<pair>/run/1_rigidbody; cpu_orig
   from the original 01_rigidbody), `pairs`, `perf` (per pair), then
   evaluate.py perf and stats -> runs/rigidbody/eval/. Never tune on these.
3. If util is still < 70 %: idle start/end seconds and surface batching are
   the levers (see PROGRESS try 5 analysis); do not add busy work.

## Ruled out / notes
- Per-model agreement with CNS is impossible (chaos); judged by ensembles.
- Do not edit src/ while a try runs from it: tries now use a src snapshot
  (H3GPU_GA must be exported; done in the scripts).
- Toppar: this checkout's carbohydrate.param/.top differ from the 2026.5.0
  install; protein bond energy differs (458.807 vs 458.822 on PeNi4). Harmless
  for rigidbody scores; matters for flexref/emref parity (use reference toppar
  or report it). Not yet emailed to the user -- include in the next email.
