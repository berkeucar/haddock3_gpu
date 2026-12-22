# Flexref restraint partitions

AI-written CPU investigation for human scientific review. The implementation
under examination is `e4fd82ea`. The CPU scripts and Linux CNS binary match
`3105ef38`. This investigation changes no production code or scientific verdict.

## Scope and impact

**All 800 development model seeds agreed with CPU/CNS** for the recorded
numbers of ambiguous restraints and the original two-partition settings.
None needed a retry. All 17,600 individual working or test assignments and
each model's next random draw matched. These comparisons used dummy records
in place of actual restraints. They cover partition logic given the same
count and order, without testing restraint parsing, energies or trajectories.

| Development input | Seeds | Records per seed | Test assignments | Mask differences | Next draw differences |
|---|---:|---:|---:|---:|---:|
| PeNi4 | 400 | 15 | 2,670 of 6,000 | 0 | 0 |
| LoGi1 | 400 | 29 | 5,933 of 11,600 | 0 | 0 |

The selector also used a single pass at the historical flexref revision
`af718df`. The development evidence gives no basis to attribute the
historical Gate 3 score discrepancy to this issue. No validation models
or outcomes were examined. The original failure, block and budgets stand.

## What differs

In 80 deliberately selected synthetic cases, the current selector differed
on 38 masks and the current velocity stream differed on one next draw.
The scalar reconstruction matched the CPU binary in all 80 cases and all
800 development cases, including retries and the first subsequent uniform.
These edge cases were chosen to expose differences. Their frequencies
do not estimate prevalence in other inputs.

The test set is excluded from working restraints. IDs below start at one.
The last column is the current `GPUTerms.active` result, executed on CPU.

| Case | Records | Partitions | Seed | CPU retries | CPU test IDs | GPU selector test IDs |
|---|---:|---:|---:|---:|---|---|
| Empty partition | 3 | 2 | 3 | 1 | 2, 3 | none |
| Empty bin other than the test set | 4 | 3 | 12345 | 1 | 3 | 2, 3 |
| Retry limit reached | 11 | 10 | 12345 | 10 | 1, 6 | 3, 9 |
| Equal counts | 2 | 2 | 1 | 0 | 2 | none |
| Rounding boundary | 6 | 2 | 56411854 | 0 | 2, 5, 6 | 1, 2, 5, 6 |
| Zero seed | 6 | 2 | 0 | 0 | 4, 6 | none |

### Reference procedure

For the single ambiguous class in the supported flexref configuration,
`read_data.cns` requests partitioning when random removal is on.
`flexref.cns` requests the last partition as the test set. The following
rules reproduce the observations.

1. Each pass consumes a uniform per restraint in input order. Assign
   `1 + int(npart * uniform)`. When counts are equal, each record goes to
   its own numbered partition, still consuming one uniform per record.
2. If **any** partition is empty, redraw the entire assignment. Allow at
   most ten retries after the first pass. Use the final pass even when
   it still has empty bins. Compare membership by record ID. Equal
   counts alone can hide a different test set.
3. CNS scales the random state by `4.656612736467923e-10`. The current
   selector's shared `CNSRandom` divides by 2147483647. The first draw
   in the boundary example is about 0.4999999979 versus 0.5000000128.
   For seed zero, CNS produces about 0.461894006 and continues from
   state 991909854. The selector's generator stays at zero.
4. When the number of records is below the requested partition count,
   `flexref.cns` invokes `noe part=1` and disables removal. Every record
   works. The fallback consumes one additional pass **even when removal
   was already off**. With one record, two requested partitions and
   seed 1, removal on consumes 12 draws. Removal off consumes one.
   With no records there are no draws.
5. `print_coorheader.cns` sets the reported partition number and test
   statistics to zero when removal is off, including the fallback.
   The GPU `engine.py` passes the configured partition number to
   `header_lines` even then. This reporting difference follows from
   source inspection. No production output files were generated.

`GPUTerms.active` makes only one pass when enabled with sufficient records.
`VelocityStream.for_model` already handles retries, equal counts and the
CNS scale. Its fallback is inside the removal-enabled branch. With
removal off and one record for two requested partitions, its next draw
at seed 1 is 0.000007826369026. CNS gives 0.131537784223035. The mask
is identical there, but the subsequent velocity draws would shift.

## Verification and reproduction

The development configurations were checked read-only against the original
`03_flexref/params.cfg` and `io.json` metadata. Both use random removal,
two partitions, no contact AIRs, only the ambiguous class and initial
seed 917. For every model, 917 plus the rigidbody index in the archived
development `starts.json` matched the original flexref seed. The probe
checks fingerprints of the ordered model/seed pairs and restraint tables.
It needs no access to the original runs. Only integers from the development
rosters enter the synthetic CNS scripts.

The pinned binary receives 34 inert labels, no bonds and bounded synthetic
coordinates. Every assignment prints above the reporting threshold.
The probe verifies that every ID occurs exactly once, reads the two sets,
counts retries and checks the next uniform to the precision of its
15-decimal dump. The CPU runner checks the binary hash and STOP and uses
temporary directories and serial, resource-limited subprocesses. It runs
no minimization, dynamics, GPU work or scheduler jobs.

From `gpu_agent/runs/flexref/eval/scripts/cnstad`, use one CPU thread and
hide CUDA. The unit tests require no CNS process or archived data.
The last command explicitly enables the pinned synthetic probes and
development metadata check.

```sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -IB -m unittest discover -s . -p 't_*_offline.py'
python3 -IB probe_partitions.py --cns --dev
```

All 77 offline tests passed, including nine new partition checks. The
tests pin the observed CPU behavior and exercise the actual selector and
stream on agreement controls. The diagnostic reports differences on the
synthetic cases so a later fix can reduce them to zero.

## For human review

A proposed correction would derive the working mask, effective reporting
partition and post-partition random state from one procedure. Check the
single and batched paths, scoring and output headers. The emref GPU path
also calls `GPUTerms.active`. Review its own script and reporting behavior
before changing shared code. Keep rigidbody's generator untouched unless
separately authorized. Require zero mask and stream differences on the
fixed probes, explicit header tests and unchanged development controls.
Implementation, scientific acceptance and GPU validation each remain
outside this investigation.
