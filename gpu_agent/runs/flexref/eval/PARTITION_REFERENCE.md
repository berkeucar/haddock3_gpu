# Flexref restraint partitions

AI-written CPU investigation and correction for human scientific review.
The CPU scripts and Linux CNS binary match `3105ef38`. The investigation
below records the behavior at `e4fd82ea`. The [implemented correction](#implemented-correction)
applies to the opt-in flexref and emref paths. No verdict changed.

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

## Differences at e4fd82ea

In 80 deliberately selected synthetic cases, the original selector differed
on 38 masks and the original velocity stream differed on one next draw.
The scalar reconstruction matched the CPU binary in all 80 cases and all
800 development cases, including retries and the first subsequent uniform.
These edge cases were chosen to expose differences. Their frequencies
do not estimate prevalence in other inputs.

The test set is excluded from working restraints. IDs below start at one.
The last column is the original `GPUTerms.active` result, executed on CPU.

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
3. CNS scales the random state by `4.656612736467923e-10`. The original
   selector's shared `CNSRandom` divides by 2147483647. The first draw
   in the boundary example is about 0.4999999979 versus 0.5000000128.
   For seed zero, CNS produces about 0.461894006 and continues from
   state 991909854. The old selector's generator stayed at zero.
4. When the number of records is below the requested partition count,
   `flexref.cns` invokes `noe part=1` and disables removal. All records
   enter the working set. The fallback consumes a pass **even when removal
   was already off**. With one record, two requested partitions and
   seed 1, removal on consumes 12 draws. Removal off consumes one.
   With no records there are no draws.
5. `print_coorheader.cns` sets the reported partition number and test
   statistics to zero when removal is off, including the fallback.
   The earlier GPU `engine.py` passed the configured partition number
   to `header_lines` even then. This difference was found by source
   inspection. No production output files were generated.

At `e4fd82ea`, `GPUTerms.active` made only one pass when enabled with
sufficient records. `VelocityStream.for_model` handled retries, equal
counts and the CNS scale. Its fallback was inside the removal-enabled
branch. With removal off and one record for two requested partitions,
its next draw at seed 1 was 0.000007826369026. CNS gives 0.131537784223035.
The mask agreed there, but the subsequent velocity draws would shift.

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

The original investigation at `43ea35dd` had 77 passing offline tests.
Its diagnostic reported synthetic differences. The updated diagnostic
fails on a difference in either the synthetic or development cases.

## Implemented correction

`ac89706d` uses `RestraintPartition.draw` in flexref's `gpu/velocity.py`
to return the working mask and the continuation of the model's CNS
random stream together. Both flexref drivers consume that pair once per
model. The emref driver and both scoring paths use `GPUTerms.active` to
replay the mask from the same rule without advancing a running model.
The rigidbody generator remains unchanged.

`33e23591` sends the effective partition number to the shared REMARK
writer and both emref finishing paths. Disabled removal reports zero
for the partition, test violations and test RMS. Working statistics
remain intact. The empty-class control exposed a failure in the packing
of zero records. An explicitly empty or comment-only table now warns
and produces empty index arrays. A nonempty table with no recognized
assignments is rejected. Missing files still fail. The energy formulas
and comparison thresholds are unchanged.

The commands above passed with **86 offline tests**. The pinned CPU
probes returned the following results after the correction.

| Input | Cases | Individual assignments | Cases requiring retries | Mask differences | Next draw differences |
|---|---:|---:|---:|---:|---:|
| Synthetic controls | 80 | 706 | 27 | 0 | 0 |
| PeNi4 development | 400 | 6,000 | 0 | 0 | 0 |
| LoGi1 development | 400 | 11,600 | 0 | 0 | 0 |

`t_partition_drivers_offline.py` checks seed order, independent streams,
working masks supplied to both modules and replay during scoring. It
exercises the real reporting code with dummy inputs, including the emref
worker initializer and task in one process. Dynamics, model I/O and
process creation are mocked in the header tests.

## For human review

Review the retry limit, equal-count assignment, rounding, empty-table
handling and the unconditional fallback in `flexref.cns` and `emref.cns`.
The probe checks a single ambiguous class, given its order and count.
The 800 metadata controls come from flexref. No emref trajectories,
GPU execution, worker processes or held-out validation runs were used.
CPU/CNS stays the default. Scientific acceptance and resumption remain
with the operator.
