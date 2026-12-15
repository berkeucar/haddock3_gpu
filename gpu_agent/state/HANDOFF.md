# Handoff

Written by session 2 (2026-12-14, started 23:31). Session 1 was blocked by
permissions; that is fixed (Bash runs).

## In-flight jobs
stage0_baseline lanes on hpce705 (6 x 10 cores, 72 h limit, started 23:52):
hpce705:2936431 hpce705:2936490 hpce705:2936557 hpce705:2936620
hpce705:2936700 hpce705:2936768
Run dirs: gpu_agent/runs/stage0_baseline/baseline_00{1..6}_20261214-2352*/
Each lane runs the arms listed in eval/lanes/laneN.txt sequentially; per arm
the output is <run_dir>/<pair>/<arm>/run, log <run_dir>/<pair>/<arm>.log,
status lines in <run_dir>/lane_status.tsv (rc per arm).
Check: `python3 gpu_agent/bin/ledger.py local-state hpce705:<pgid>` (exit 3 =
still running) and `cat <run_dir>/lane_status.tsv`.

## stage0_baseline status
- try 1 done: platform check exact (emref bit-identical on hpce705), reseed
  proof PASS. eval/platform_check.md.
- Scripts: runs/stage0_baseline/eval/scripts/ (prep_arm.py builds an
  --extend-run dir from the original run: copies 00_topoaa, the 400 selected
  rigidbody models, 02_seletop (or 03_flexref+04_seletop for emref_only),
  repoints io.json paths with jsonpickle, +20000 seeds).
- New run folder names: flexref_end -> 03_flexref, 04_seletop, 05_emref, ...
  (same as original); emref_only -> 0_topoaa, 1_flexref, 2_seletop, 3_emref.
- When lanes finish: collect metrics (collect_metrics.py models/pairs/final)
  for flexref, emref, integration with arms cpu_orig (original run) and
  cpu_reseed (new runs); then email step 5 (noise table, NOISE_ALARM, which
  metrics are deterministic, platform check result).

## rigidbody status
Stage started (ledger). No tries used. Energy reference in
src/haddock/modules/sampling/rigidbody/gpu/{cnsio.py,energy_ref.py} matches
CNS exactly for vdw/elec/AIR (probe in gpu_agent/runs/rigidbody/dev/probe/).
Key protocol facts learned (rigidbody.cns @ 3105ef38):
- bestener.cns uses $bsa and $desolv, but bsa.cns sets $saburied/$edesolv,
  so best-of-(original, 180-rotated) is chosen on 0.01 vdw + elec + 0.01 air
  (air at scale 50, working set only). SASA is needed only for the final REMARKs.
- protocol: separate (orient each molecule, place at +-spacing*(0.792,-0.527,
  -0.308), spacing = 25 + max extent, random which goes where, +-5 A jitter),
  random uniform rotation of each molecule, 5 rounds of rotation-only rigid
  minimisation of each chain in turn with AIR only (scale 1,2,4,8,16; 500
  steps, drop 10, tole 0.1), then rotation-only all (1000 steps), then
  rot+trans 500, rot+trans 500 (AIR scale 32), bestener, rotate peptide 180
  deg about the inter-interface-centre axis, 250+250 rot+trans, bestener,
  final energies at the best pose, SASA/desolv, `coor orient` on segid A.
- CNS `minimize rigid` source is not available (varia/cns1.3 has only the
  HADDOCK patches); its minimiser (ZXCGR-style CG) must be approximated.

## Uncommitted work from the end of session 2 (note added by the user's assistant)
Session 2 hit the Claude plan's usage limit at 00:21 on 2026-12-15, mid-task,
after this handoff was written (23:53). These rigidbody files are in the
working tree but not committed and not described anywhere:
- src/haddock/modules/sampling/rigidbody/gpu/zxcgr_ref.py (new, 00:01)
- src/haddock/modules/sampling/rigidbody/gpu/energy_ref.py (+90 lines, 00:04)
- src/haddock/modules/sampling/rigidbody/gpu/protocol_ref.py (new, 00:17)
They are probably the minimiser approximation and the protocol reference.
Nobody has checked them: they may be unfinished or broken. Before your first
commit, read them, test what they claim (energy_ref must still match the CNS
probe), and commit them on their own with a subject that says what they are
and whether they work. bin/commit.sh runs `git add -A`, so otherwise they
would be committed unnoticed under another subject.
