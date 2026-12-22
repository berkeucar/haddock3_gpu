#!/bin/bash
# The only sanctioned way for the agent to run cluster jobs and heavy CPU jobs.
#
#   submit_job.sh <stage> <kind> <partition|BASELINE_HOST> [--gpus N] [--cpus N]
#                 [--mem 32G] [--hours H] -- <command ...>
#
# kind=try         debugging try: wall limit TRY_MINUTES, counts toward MAX_TRIES
# kind=validation  held-out validation run: <= VALIDATION_HOURS, MAX_VALIDATIONS
# kind=baseline    CPU noise-baseline (cpu_reseed) job, stage0 only, run on
#                  BASELINE_HOST (hpce705) directly, not through Slurm
#
# Slurm jobs get a numeric id. A job on BASELINE_HOST gets the id
# "<host>:<pgid>": it runs in its own process group at nice BASELINE_NICE under
# `timeout`, and its --cpus count against MAX_CONCURRENT_CPU_CORES. Cancel either
# kind with bin/cancel_job.sh, wait with bin/wait_job.sh.
#
# The command runs from AGENT_ROOT inside the agent env (if it exists). GPU use
# is sampled every second into <run_dir>/gpu_util.csv and summarised into
# gpu_summary.json. Prints "JOBID <id> RUN_DIR <dir>".
set -euo pipefail
GA=$(CDPATH= cd -L -- "$(dirname -- "$0")/.." && pwd -L)
python3 -IB "$GA/hooks/guard.py" --check
source "$GA/config.env"
ledger() { python3 -IB "$GA/bin/ledger.py" "$@"; }

stage=${1:?stage}; kind=${2:?kind}; part=${3:?partition}; shift 3
gpus=1; cpus=8; mem=32G; hours=""
while [ $# -gt 0 ] && [ "$1" != -- ]; do
  case $1 in
    --gpus) gpus=$2; shift 2;; --cpus) cpus=$2; shift 2;;
    --mem) mem=$2; shift 2;; --hours) hours=$2; shift 2;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
[ "${1:-}" = -- ] || { echo "missing -- <command>" >&2; exit 2; }
shift
(( $# )) && [[ -n $1 ]] || { echo "empty command" >&2; exit 2; }
argv=("$@")
parity_worker=0
# A printable description for the ledger only. The job receives the original argv.
printf -v description '%q ' "${argv[@]}"

in_list() { local x=$1; shift; for y in $*; do [ "$x" = "$y" ] && return 0; done; return 1; }
case $kind in
  try)
    if [[ $1 == parity ]]; then
      if [[ $# != 1 || $gpus != 1 || ( $stage != flexref_v2 && $stage != emref ) ]]; then
        echo "parity requires one GPU, emref or flexref_v2 and no other arguments" >&2; exit 2
      fi
      parity_worker=1
      argv=(python3 -IB "$GA/analysis/parity_attempt.py")
    fi
    allowed="$TRY_PARTITIONS"; [ "$stage" = stage0_baseline ] && allowed="$allowed $BASELINE_HOST"
    in_list "$part" $allowed || { echo "try partitions: $allowed" >&2; exit 2; }
    time="00:${TRY_MINUTES}:00"
    # Validation pairs are held out: never named by a debugging try, directly
    # or through a file the command reads. (Plain `if`, not `&&`: a trailing
    # false test would make `set -e` kill this check without a word.)
    files=()
    for w in "${argv[@]}"; do
      case $w in
        *fr_validation.sh*|*em_validation.sh*|*validation_pairs.txt*)
          echo "refused: held-out validation inputs in a development try" >&2; exit 2;;
      esac
      if [[ -f $w ]]; then files+=("$w"); fi
      if [[ $w != /* && -f $AGENT_ROOT/$w ]]; then files+=("$AGENT_ROOT/$w"); fi
    done
    while IFS= read -r p || [[ -n $p ]]; do
      if [ -z "$p" ]; then continue; fi
      hit=0
      for arg in "${argv[@]}"; do
        if [[ $arg == *"$p"* ]]; then hit=1; break; fi
      done
      for file in "${files[@]}"; do
        if grep -qF -- "$p" "$file"; then hit=1; break
        elif [[ $? != 1 ]]; then echo "cannot check input file" >&2; exit 2; fi
      done
      if [ "$hit" = 1 ]; then
        echo "refused: a try may not reference held-out validation pair $p" >&2
        echo "debug on gpu_agent/panels/dev_pairs.txt instead" >&2
        exit 2
      fi
    done < "$GA/panels/validation_pairs.txt";;
  validation)
    if [[ $stage == flexref_v2 || $stage == emref ]]; then
      worker=$GA/runs/flexref/eval/scripts/fr_validation.sh
      if [[ $stage == emref ]]; then worker=$GA/runs/emref/eval/scripts/em_validation.sh; fi
      if [[ $# != 2 || $1 != bash || $2 != "$worker" || ! $gpus =~ ^[1-9][0-9]*$ ]]; then
        echo "revised validation requires a GPU and bash $worker" >&2; exit 2
      fi
    fi
    in_list "$part" $VALIDATION_PARTITIONS || { echo "validation partitions: $VALIDATION_PARTITIONS" >&2; exit 2; }
    h=${hours:-$VALIDATION_HOURS}; (( h <= VALIDATION_HOURS )) || { echo "max $VALIDATION_HOURS h" >&2; exit 2; }
    time="$(printf %02d "$h"):00:00";;
  baseline)
    [ "$part" = "$BASELINE_HOST" ] || { echo "baseline jobs run on $BASELINE_HOST" >&2; exit 2; }
    h=${hours:-$BASELINE_HOURS}; (( h <= BASELINE_HOURS )) || { echo "max $BASELINE_HOURS h" >&2; exit 2; }
    time="$h:00:00";;
  *) echo "kind must be try|validation|baseline" >&2; exit 2;;
esac
local_job=0
if [ "$part" = "$BASELINE_HOST" ]; then
  local_job=1; gpus=0
  (( cpus >= 1 && cpus <= MAX_CONCURRENT_CPU_CORES )) || { echo "--cpus 1..$MAX_CONCURRENT_CPU_CORES" >&2; exit 2; }
fi

# Serialize the last budget slot through scheduler submission and recording.
exec 9>"$GA/state/submit.lock"
flock -n 9 || { echo "another campaign submission or transition is in progress" >&2; exit 2; }
ledger can-submit "$stage" "$kind" >/dev/null

# Run a shell snippet on BASELINE_HOST (here if this is that host).
on_host() {
  if [ "$(hostname -s)" = "$BASELINE_HOST" ]; then bash -c "$1"
  else timeout 60 ssh -o BatchMode=yes "$BASELINE_HOST" "$1"; fi
}

# Concurrency caps (your own jobs share these resources).
if (( local_job )); then
  # Cores held by agent jobs still alive on BASELINE_HOST (one "pgid cpus"
  # file per job; a dead or reused group only ever over-counts).
  ncpu=$(on_host 's=0; for f in '"$GA"'/runs/*/*/localjob; do [ -f "$f" ] || continue
           read g c < "$f"; kill -0 -- "-$g" 2>/dev/null && s=$((s+c)); done; echo $s') \
    || { echo "could not reach $BASELINE_HOST" >&2; exit 1; }
  if (( ncpu + cpus > MAX_CONCURRENT_CPU_CORES )); then
    echo "refused: agent jobs on $BASELINE_HOST hold $ncpu cores (cap $MAX_CONCURRENT_CPU_CORES)" >&2; exit 3; fi
else
  q=$(timeout 60 ssh -o BatchMode=yes "$SLURM_HOST" 'squeue -u $USER -h -o "%j|%C|%b"') \
    || { echo "UNKNOWN: cannot verify GPU concurrency" >&2; exit 2; }
  ngpu=$(awk -F'|' '$1 ~ /^h3gpu-/ && $3 ~ /gpu/' <<<"$q" | wc -l)
  if (( gpus > 0 && ngpu >= MAX_CONCURRENT_GPU_JOBS )); then
    echo "refused: $ngpu agent GPU jobs already queued/running (cap $MAX_CONCURRENT_GPU_JOBS)" >&2; exit 3; fi
fi

budget=$(ledger can-submit "$stage" "$kind")
read -r _ slot source_tree <<< "$budget"
n=${slot%/*}
run_dir=$GA/runs/$stage/${kind}_$(printf %03d "$n")_$(date +%Y%m%d-%H%M%S)
[[ ! -L $GA/runs/$stage ]] || { echo "refused linked stage directory" >&2; exit 2; }
mkdir -p "$GA/runs/$stage"
mkdir "$run_dir"  # An attempt must never inherit an existing directory.
mkdir "$run_dir/tmp"
name="h3gpu-${stage}-${kind}${n}"

{ echo "#!/bin/bash"
  echo "set -eo pipefail"
  printf 'cd -- %q\n' "$AGENT_ROOT"
  printf 'if [[ -x %q ]]; then export PATH=%q:"$PATH"; fi\n' "$AGENT_ENV/bin/python" "$AGENT_ENV/bin"
  printf 'export H3GPU_RUN_DIR=%q\n' "$run_dir"
  if [[ $stage == flexref_v2 || $stage == emref ]]; then
    printf 'export H3GPU_SOURCE_TREE=%q\n' "$source_tree"
    # An allocation can start before sbatch has returned its ID to the wrapper.
    cat <<'WAIT_FOR_RECORD'
for i in {1..60}; do
  [[ -s $H3GPU_RUN_DIR/jobid ]] && break
  sleep 1
done
[[ -s $H3GPU_RUN_DIR/jobid && $(cat "$H3GPU_RUN_DIR/jobid") == "${SLURM_JOB_ID:?}" ]]
python3 -IB gpu_agent/hooks/guard.py --check
[[ $(git rev-parse HEAD:src) == "$H3GPU_SOURCE_TREE" ]]
WAIT_FOR_RECORD
    if [[ $kind == try ]]; then
      cat <<'DEV_SOURCE'
mkdir "$H3GPU_RUN_DIR/src_snapshot"
git archive "$H3GPU_SOURCE_TREE" haddock | tar -C "$H3GPU_RUN_DIR/src_snapshot" -xf -
export PYTHONPATH="$H3GPU_RUN_DIR/src_snapshot" H3GPU_GA="$PWD/gpu_agent"
DEV_SOURCE
    fi
  fi
  printf 'set --'
  printf ' %q' "${argv[@]}"
  printf '\n"$@"\n'
} > "$run_dir/cmd.sh"

if (( local_job )); then
  hrs=${time%%:*}; (( 10#$hrs > 0 )) || hrs=0
  mins=$(( 10#$hrs * 60 + 10#$(cut -d: -f2 <<<"$time") ))
  cat > "$run_dir/job.local" <<EOF
#!/bin/bash
# Local job on $BASELINE_HOST. timeout makes itself a process-group leader, so
# this shell's pgid identifies the whole job.
export TMPDIR=$run_dir/tmp OMP_NUM_THREADS=$cpus
cd $run_dir
ps -o pgid= \$\$ | tr -d ' ' > pgid.tmp && mv pgid.tmp pgid
echo "host \$(hostname) start \$(date +%s) gpus=none cpus=$cpus" > meta.txt
bash $run_dir/cmd.sh; rc=\$?
echo "end \$(date +%s) rc \$rc" >> meta.txt
exit \$rc
EOF
  # Close every inherited descriptor above 2 first: a pipe held open by the
  # job would keep the caller (and a Bash tool call) waiting until it ends.
  python3 -IB "$GA/hooks/guard.py" --check
  closefds='for f in /proc/$$/fd/*; do n=${f##*/}; [ "$n" -gt 2 ] 2>/dev/null && eval "exec $n>&-"; done 2>/dev/null;'
  on_host "$closefds cd $run_dir || exit 1; setsid nohup bash -c 'nice -n $BASELINE_NICE timeout --kill-after=300 ${mins}m bash $run_dir/job.local; echo \"wrapper_rc \$?\" >> $run_dir/meta.txt' > $run_dir/job.out 2> $run_dir/job.err < /dev/null &" \
    || { echo "could not start the job on $BASELINE_HOST" >&2; exit 1; }
  for _ in $(seq 40); do [ -s "$run_dir/pgid" ] && break; sleep 0.5; done
  pgid=$(cat "$run_dir/pgid" 2>/dev/null || true)
  [[ $pgid =~ ^[0-9]+$ ]] || { echo "job did not start; see $run_dir/job.err" >&2; exit 1; }
  echo "$pgid $cpus" > "$run_dir/localjob"
  jobid="$BASELINE_HOST:$pgid"
  H3GPU_RUN_DIR="$run_dir" ledger record-job "$stage" "$kind" "$jobid" "$part" "$description"
  echo "$jobid" > "$run_dir/jobid"
  echo "JOBID $jobid RUN_DIR $run_dir"
  exit 0
fi

gres=""; (( gpus > 0 )) && gres="#SBATCH --gres=gpu:$gpus"
cat > "$run_dir/job.sbatch" <<EOF
#!/bin/bash
#SBATCH -J $name
#SBATCH -p $part
#SBATCH -t $time
#SBATCH -c $cpus
#SBATCH --mem=$mem
$gres
#SBATCH -o $run_dir/slurm.out
#SBATCH -e $run_dir/slurm.err
export TMPDIR=$run_dir/tmp
cd $run_dir
echo "host \$(hostname) start \$(date +%s) gpus=\${CUDA_VISIBLE_DEVICES:-none}" > meta.txt
echo "\${CUDA_VISIBLE_DEVICES:-}" > devices
MON=""
if [ $gpus -gt 0 ] && [ -n "\${CUDA_VISIBLE_DEVICES:-}" ]; then
  # -i: these nodes expose every GPU on the host, so sample only ours.
  nvidia-smi -i "\$CUDA_VISIBLE_DEVICES" \\
    --query-gpu=timestamp,index,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \\
    --format=csv,noheader,nounits -lms 1000 > gpu_util.csv 2>/dev/null & MON=\$!
fi
bash $run_dir/cmd.sh; rc=\$?
[ -n "\$MON" ] && kill \$MON 2>/dev/null
if [[ $parity_worker == 1 && \$rc == 0 ]]; then
  receipt=\$(sha256sum parity_complete.json) || exit 1
  echo "parity \${receipt%% *}" >> meta.txt || exit 1
fi
echo "end \$(date +%s) rc \$rc" >> meta.txt
[ -s gpu_util.csv ] && python3 $GA/bin/gpu_util.py $run_dir > gpu_summary.json
exit \$rc
EOF

python3 -IB "$GA/hooks/guard.py" --check
out=$(timeout 60 ssh -o BatchMode=yes "$SLURM_HOST" \
        "sbatch --parsable $run_dir/job.sbatch" 2>&1) \
  || { echo "could not reach $SLURM_HOST / sbatch failed: $out" >&2; exit 1; }
jobid=${out%%;*}
[[ $jobid =~ ^[0-9]+$ ]] || { echo "sbatch failed: $out" >&2; exit 1; }
H3GPU_PARITY_WORKER="$parity_worker" H3GPU_SOURCE_TREE="$source_tree" H3GPU_RUN_DIR="$run_dir" \
  ledger record-job "$stage" "$kind" "$jobid" "$part" "$description"
echo "$jobid" > "$run_dir/jobid"
echo "JOBID $jobid RUN_DIR $run_dir"
