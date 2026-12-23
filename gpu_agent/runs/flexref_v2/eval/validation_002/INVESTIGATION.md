# Investigation of flexref v2 validation 2

[Job 9987046](REPORT.md) failed during execution. The investigation
uses the recorded failures to locate the checks and synthetic fixtures
to test them. It does not run the held-out panel, calculate partial
verdicts or modify the candidate at `0374885c`.

## Permission failure on the local selection file

At approximately 13:44:04 MST on 2026-12-23, the preparation process on
dlhost13 received `EACCES` opening the **second write** to the attempt's
`run/02_seletop/io.json`. The traceback reaches
[prep_arm.py line 196](../../../stage0_baseline/eval/scripts/prep_arm.py#L196)
and the open in `Path.write_text`. There was no GPU invocation for this pair.

The frozen preparer copies the original file with `copy2`, then
[rewrites it](../../../stage0_baseline/eval/scripts/prep_arm.py#L179)
with paths pointing into the new run. It reads this copy back, converts
each distinct model's seed to an integer and adds the requested offset.
The second write happens even for offset zero. The first write and
read therefore succeeded. The second open failed before the seed table
and configuration were written. The original reference was never
the destination.

Read-only inspection from hpce705 found the following.

- All ten attempted pairs' original selection files had mode 0644 and
  the current user's UID. All ten local selection files had mode 0644,
  the same UID and write access for the inspecting user. The failed
  copy is a regular file with one link. Its containing directory permits
  the owner to write. The reported POSIX ACLs for both contain only
  owner, group and other entries.
- The failed copy is 23,236,235 bytes. Its last modification was
  13:44:00.576 MST. Its SHA-256 is
  `8399f6df9a52794ffb0e1caac82f8ca3729cbe4468db1afb0ed9bb7b299c9164`.
- The inspection host sees an NFSv3 mount. Present-day access from this
  host cannot establish which identity, access checks or filesystem
  conditions applied to the worker at the instant of failure.

### Isolated reproduction

Run `gpu_agent/env/bin/python -IB gpu_agent/runs/flexref_v2/eval/scripts/t_preparation_offline.py -v`
at the repository root. The [four tests](../scripts/t_preparation_offline.py)
exercise the frozen preparer with private synthetic inputs and output
paths under a temporary directory. All four passed on hpce705.

| Condition | Observation |
|---|---|
| Writable input and offset zero | Write, read, write. The seed, shared reference and rewritten path survive. |
| Synthetic source mode 0444 | The copied mode prevents the **first** rewrite. |
| Injected denial on the first open for writing | The copy retains the original paths. |
| Injected denial on the second open for writing | The repointed file remains, the seed table and config are absent, and the existing run cannot be reused. |

The second injected denial reproduces the failure location and artifact
pattern. The ordinary read-only source explanation conflicts with both
the first successful write and the observed modes. The source of the
actual denial remains unresolved.

### Next evidence to obtain

A storage administrator could check the worker and server access records
for dlhost13 at that timestamp. No external contact was made. For an
approved infrastructure change, record the effective UID and GID,
operation, errno and file and directory metadata at failure. Consider
preparing the final selection metadata in memory and publishing once
into a fresh directory. Verify serialization, shared references, paths
and seeds for every arm first. The preparer is frozen. Changing it
requires operator authorization and a renewed manifest. Do not change
reference permissions or resume in a partial directory.
