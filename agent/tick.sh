#!/bin/bash -l
# One unattended agent tick. Called by scrontab; safe to run by hand.
set -o pipefail
R=$HOME/cneg-release
A=$HOME/cneg_agent                      # state + logs, outside git, outside scratch
mkdir -p "$A/runs"
TS=$(date +%Y-%m-%dT%H:%M:%S)
note() { echo "## $TS [tick.sh] $*" >> "$A/LOG.md"; echo "$*"; }

# --- one tick at a time (mkdir is atomic; clear locks older than 3 h) ----------
LOCK=$A/.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +180)" ]; then rmdir "$LOCK"; mkdir "$LOCK" || exit 0
  else exit 0; fi
fi
trap 'rmdir "$LOCK"' EXIT

# --- environment ---------------------------------------------------------------
export CNEG=/scratch/katkam_l_neu/cneg HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
export PATH=$HOME/.local/bin:$PATH
source "$HOME/.claude_token"
module purge 2>/dev/null; module load miniforge3 2>/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate cneg_metrics
[ -f "$A/STATE.json" ] || echo '{"jobs": [], "tasks": {}}' > "$A/STATE.json"

# --- skip the model call when there is provably nothing to do -------------------
cd "$R" || { note "repo missing"; exit 1; }
git checkout -q main && git pull -q --rebase || { note "git pull failed; skipped"; exit 1; }
NJOBS=$(python3 -c "import json;print(len(json.load(open('$A/STATE.json'))['jobs']))")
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

timeout 45m claude -p "$(cat agent/TICK_PROMPT.md)" \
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
exit $rc
