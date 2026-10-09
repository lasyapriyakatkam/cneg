#!/bin/bash -l
# One unattended agent tick. Triggered by: a finished SLURM job (dependency),
# a "continue" request from the previous tick, or the twice-daily scrontab net.
set -o pipefail
R=$HOME/cneg-release
A=$HOME/cneg_agent                      # state + logs, outside git, outside scratch
SB=$R/agent/tick_job.sbatch
MAX_SELF=12                             # max self-scheduled ticks per day (runaway guard)
mkdir -p "$A/runs"
TS=$(date +%Y-%m-%dT%H:%M:%S)
note() { echo "## $TS [tick.sh] $*" >> "$A/LOG.md"; echo "$*"; }

# --- self-scheduling with a daily cap ------------------------------------------
CAPF=$A/selfsched_$(date +%F)
queue_tick() {  # queue_tick <name> <sbatch args...>
  local n; n=$(cat "$CAPF" 2>/dev/null || echo 0)
  if [ "$n" -ge "$MAX_SELF" ]; then note "cap: $MAX_SELF self-scheduled ticks today; not queuing $1"; return 1; fi
  if sbatch -Q --parsable -J "$1" "${@:2}" "$SB" >/dev/null; then
    echo $((n + 1)) > "$CAPF"; note "queued $1 ($*)"
  else return 1; fi
}

# --- one tick at a time; a SLURM-triggered tick that finds the lock retries later
LOCK=$A/.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +180)" ]; then rmdir "$LOCK"; mkdir "$LOCK" || exit 0
  else
    [ -n "$SLURM_JOB_ID" ] && queue_tick cneg_tick_retry --begin=now+10minutes
    exit 0
  fi
fi
trap 'rmdir "$LOCK"' EXIT

# --- environment ---------------------------------------------------------------
export CNEG=/scratch/katkam_l_neu/cneg HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
export PATH=$HOME/.local/bin:$PATH
source "$HOME/.claude_token"
module purge 2>/dev/null; module load miniforge3 2>/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate cneg_metrics
[ -f "$A/STATE.json" ] || echo '{"jobs": [], "tasks": {}, "next": "idle"}' > "$A/STATE.json"
jq_() { python3 -c "import json,sys;s=json.load(open('$A/STATE.json'));print(eval(sys.argv[1]))" "$1"; }

# --- skip the model call when there is provably nothing to do -------------------
cd "$R" || { note "repo missing"; exit 1; }
if ! out=$( { git checkout -q main && git pull -q --rebase; } 2>&1 ); then note "git pull failed; skipped: $(echo $out | head -c 300)"; exit 1; fi
NJOBS=$(jq_ "len(s['jobs'])")
NTASK=$(grep -c '^- \[ \] \[agent-ok\]' agent/TASKS.md)
if [ "$NJOBS" -eq 0 ] && [ "$NTASK" -eq 0 ]; then note "idle: no jobs, no agent-ok tasks"; exit 0; fi

# --- work on today's branch ----------------------------------------------------
BR=agent/$(date +%F)
git fetch -q origin
if git ls-remote --exit-code --heads origin "$BR" >/dev/null; then
  git checkout -q -B "$BR" "origin/$BR" && git rebase -q main || { git rebase --abort; note "rebase failed on $BR"; exit 1; }
else
  git checkout -q -B "$BR" main
fi

ALLOW="Read,Grep,Glob,Edit,Write,\
Bash(sbatch *),Bash(squeue *),Bash(sacct *),\
Bash(git status*),Bash(git diff*),Bash(git log*),Bash(git add *),Bash(git commit *),\
Bash(python -m pytest *),Bash(python src/*),Bash(python3 src/*),\
Bash(ls *),Bash(head *),Bash(tail *),Bash(wc *),Bash(cat *),Bash(sha256sum *),\
Bash(mkdir -p /scratch/katkam_l_neu/cneg/*)"

timeout 45m claude -p "Current time: $TS (use it in log headers). Branch: $BR.

$(cat agent/TICK_PROMPT.md)" \
  --allowedTools "$ALLOW" --add-dir "$CNEG" --add-dir "$A" --max-turns 30 --output-format json \
  > "$A/runs/$TS.json" 2> "$A/runs/$TS.err"
rc=$?

# --- guard: never push changes to protected paths ------------------------------
BAD=$(git diff --name-only main...HEAD | grep -E '^(results/|benchmark/|configs/|CLAUDE\.md|docs/C-NEG_|agent/TASKS\.md)' || true)
if [ -n "$BAD" ]; then
  note "ALERT: protected paths changed, NOT pushed: $(echo $BAD)"
elif [ -n "$(git log --oneline main..HEAD)" ]; then
  git push -q origin "$BR" && note "pushed $BR ($(git log --oneline main..HEAD | wc -l) commits)"
fi
if [ -n "$(git status --porcelain)" ]; then
  note "WARNING: uncommitted changes left on $BR; staying on branch for review"
else
  git checkout -q main
fi
note "claude exit $rc"

# --- schedule the next wake-up -------------------------------------------------
# 1) one follow-up tick per in-flight job, released when that job ends (any state)
for id in $(jq_ "' '.join(str(j['id']) for j in s['jobs'])"); do
  squeue -h -u "$USER" -n "cneg_tick_after_$id" | grep -q . && continue
  queue_tick "cneg_tick_after_$id" --dependency=afterany:"$id" \
    || queue_tick "cneg_tick_after_$id" --begin=now+1minute   # job already gone from SLURM
done
# 2) the agent asked to continue right away (more steps, nothing to wait for)
[ "$rc" -eq 0 ] && [ "$(jq_ "s.get('next','idle')")" = "now" ] && queue_tick cneg_tick_continue --begin=now+5minutes
exit $rc
