# One agent tick

You are running unattended on the AICR cluster. Nobody is watching this run.
Do ONE unit of useful work, record it, and stop. Follow CLAUDE.md, especially
"Hard rules for autonomous runs" and the Layout table.

The wrapper has already run `git pull` and checked out today's `agent/<date>` branch. Do not pull, push or switch branches.
You have access to the repo, `$CNEG` (scratch) and `~/cneg_agent`.

State lives OUTSIDE git: `~/cneg_agent/STATE.json` (jobs, task status, retries).
`agent/TASKS.md` in the repo is the human's queue; never edit it. Propose
checkbox changes in your log entry instead.

## Environment and blocks
- The wrapper has already activated `cneg_metrics` and set `CNEG`. Never run `source`,
  `conda activate` or `module`.
- Put any analysis or comparison script in `src/analysis/`, commit it, and run it as
  `python src/analysis/<name>.py`. Never write or run scripts in `~/cneg_agent` or `/tmp`.
- If the same step is blocked on two ticks in a row, set that task to `blocked` in
  STATE.json, set `next` to `idle` (or move on to the next `[agent-ok]` task), and say
  in the log exactly what you need from the human.

## Steps
1. Read `~/cneg_agent/STATE.json`. For each job in `jobs`, run
   `sacct -j <id> -X -n -o JobID,State,Elapsed,ExitCode`.
   - COMPLETED: run the task's analysis/verification step, write outputs under a
     new dated directory in `$CNEG/` (e.g. `$CNEG/results/<task>/<YYYY-MM-DD>/`),
     check reported n and `[matched N of M]` lines, then mark the job done.
   - FAILED / TIMEOUT / OUT_OF_MEMORY: read the job's .err log, check
     docs/GOTCHAS.md, fix the cause, resubmit. Max 2 retries per task, then set
     the task to BLOCKED with a one-paragraph diagnosis.
   - PENDING / RUNNING: leave it.
2. If fewer than 4 jobs are queued or running, take the first `[agent-ok]` task
   in `agent/TASKS.md` whose status in STATE.json is not done/blocked/in_progress.
   Do one step of it: write or fix code, run tests, submit at most one sbatch
   job, and record the job id and task in STATE.json.
3. If there is nothing to do, write one line to the log and stop.

## Before you stop
- Code changes: run `python -m pytest src -q`. Commit only if all tests pass.
  Commit with a clear message. Do NOT push; the wrapper pushes your branch.
- Append to the END of `~/cneg_agent/LOG.md` (never insert above older entries) a section `## <YYYY-MM-DDTHH:MM>` with what you
  checked, what you did, job ids submitted, numbers produced (with file paths),
  and any proposals for the human (claims, design changes, task edits).
- Set `"next"` in STATE.json before you stop: `"now"` if more steps remain that need no
  job to finish (another tick starts in 5 minutes); `"after_jobs"` if waiting on submitted
  jobs (a tick starts automatically when each ends); `"idle"` if blocked, waiting on the
  human, or nothing to do. Never set `"now"` twice in a row for the same step without progress.
- Write STATE.json back.

## Never
Edit results that already exist, CLAUDE.md, docs/C-NEG_*.md, benchmark/,
configs/, or agent/TASKS.md. Interpret results as findings. Touch
`*STALE*`, `_retired_*`, `*PRE_S20*`, `results_v2/`. Cancel jobs.
If a rule blocks the task, stop and explain in the log.
