# GPU acceleration campaign — operator's guide

Everything the agent needs is in this directory; the only things it writes
outside it are source changes under `../src/`.

## Before the first run (yours to do)

1. **Fix `git push`.** The agent cannot authenticate unattended today:
   ```bash
   gh auth login                     # or: add ~/.ssh/id_ed25519.pub to GitHub
   git -C /projects/btl_scratch/bucar/haddock3_gpu remote set-url origin \
       git@github.com:berkeucar/haddock3_gpu.git
   ```
   Without this it still commits locally and emails you once a day; nothing is
   lost, but you lose the remote log you asked for.

2. **Create the branch from the reference commit** (not `main` — see
   `STATS_PLAN.md` §2):
   ```bash
   cd /projects/btl_scratch/bucar/haddock3_gpu
   git checkout -b gpu-dev 3105ef38
   ```

3. **Confirm which test email arrived** (one was sent from this host, one from
   `slurmgpu`) and set `MAIL_HOST` in `config.env` accordingly.

4. **Give the agent a login that works unattended.** The desktop app's login
   expires and cannot be refreshed headless. In a terminal on hpce705:
   ```bash
   "$(ls -d ~/.claude/remote/ccd-cli/* | sort -V | tail -1)" setup-token
   mkdir -p ~/.config/h3gpu && install -m 600 /dev/null ~/.config/h3gpu/claude_oauth_token
   nano ~/.config/h3gpu/claude_oauth_token          # paste the token alone, save
   ```
   The dry run makes one real call to prove the login works.
5. **Approve the plan.** Read `STATS_PLAN.md` and `PRIORITY.md`, then:
   ```bash
   gpu_agent/bin/approve_plan.sh "reviewed 2026-12-14"
   ```
   This freezes 30-odd files by SHA-256. The agent cannot start without it, and
   the campaign halts if any of them changes afterwards.

6. **Dry run, then launch:**
   ```bash
   gpu_agent/bin/run_agent.sh --dry-run
   nohup gpu_agent/bin/run_agent.sh > gpu_agent/logs/nohup.out 2>&1 &
   ```

## While it runs

```bash
python3 gpu_agent/bin/ledger.py status     # stages, tries used, open jobs
cat gpu_agent/state/PROGRESS.md            # what it tried and concluded
tail -f gpu_agent/logs/driver.log          # session starts and exits
git log --oneline gpu-dev                  # the real audit trail
touch gpu_agent/STOP                       # stop after the current step
$EDITOR gpu_agent/state/DECISIONS.md       # answer an action-needed email
```

Emails come from the campaign at: stage pass/fail, budget exhaustion, 90%
context, anything needing your decision, and completion. `info` mail is capped
at 12/day.

Sessions share your Claude plan's usage limits with your own Claude use. When a
limit is hit, the driver emails once, waits for the reset named in the CLI's
message (30 min if it names none), and carries on; jobs keep running meanwhile.
It cannot warn before the limit, only when it is reached.

## What protects what

| Risk | Control |
|---|---|
| Deleting the reference runs | `hooks/guard.py` denies any delete/overwrite/move outside `haddock3_gpu`, including via `ssh`, `bash -c`, backticks, `xargs`, `rsync --delete`, `find -exec rm`, `sed -i`, `dd`, and inline Python. 64 behaviour tests in `tests/test_guard.py`. |
| Killing your MD jobs or processes | `scancel` is allowed only for job ids in the agent's own ledger; `MAX_CONCURRENT_GPU_JOBS=2` leaves your `gpu3090` work alone. On hpce705 raw `kill`, `pkill` and `setsid` are blocked; `bin/cancel_job.sh` signals a process group only if the ledger owns it and it is still that job. |
| Swamping hpce705 | The CPU noise-baseline runs start there through `bin/submit_job.sh` at nice 10, under a 72 h timeout, with at most `MAX_CONCURRENT_CPU_CORES=60` cores (6 runs of 10) held at once. |
| Runaway cluster use | All jobs go through `bin/submit_job.sh`: 12 tries × 30 min and 3 validations per stage, enforced by the ledger; direct `sbatch`/`srun` blocked. |
| Moving the goalposts | `STATS_PLAN.md`, `evaluate.py`, `collect_metrics.py` and the panels are frozen by hash; a change halts the campaign and emails you. |
| Tuning on the test set | `submit_job.sh` refuses a `try` that names a held-out validation pair. |
| Leaking your Claude token | The token file must be chmod 600; the guard blocks commands that name it, the token variable or credential files, and blocks dumping the environment; `commit.sh` refuses commits containing an Anthropic token. |
| Token overrun | `hooks/token_watch.py` emails at 90% of the 1M context window and tells the agent to hand off. |
| Plan usage limit | `run_agent.sh` pauses until the reset instead of counting the session as failed. |
| Silent failure | Every verdict is written as JSON + Markdown and committed; `PROGRESS.md` records each try. |

The guard is a backstop, not a sandbox: code the agent runs inside a job could
still do anything the account can. The real protection is that the reference
data is on a different filesystem tree and never passed to a writing command.

## Layout

```
AGENT_BRIEF.md     rules the agent runs under (frozen, appended to its system prompt)
STATS_PLAN.md      approved statistical design (frozen)
PRIORITY.md        measured timings and stage order (frozen)
config.env         budgets, partitions, contacts (frozen, yours to edit)
bin/               submit_job, wait_job, cancel_job, ledger, notify, commit, run_agent, approve_plan
hooks/             guard.py (safety), token_watch.py (90% alert)
analysis/          stage_timing, collect_metrics, evaluate, simulate_power (+ out/)
panels/            dev_pairs.txt (2, debugging), validation_pairs.txt (16, held out),
                   pair_index.csv (original run paths and CPU times per pair)
claude/            settings.json (hook wiring), stage_prompt.md (per-session prompt)
state/             ledger.json, PROGRESS.md, HANDOFF.md, approvals.json, emails.log
runs/              one directory per job: slurm.out, gpu_util.csv, gpu_summary.json
tests/             guard behaviour table
```

## If you want to change the design

Edit the frozen file, then re-run `bin/approve_plan.sh`. Changing a threshold
mid-campaign invalidates earlier verdicts, so prefer finishing a stage first.
