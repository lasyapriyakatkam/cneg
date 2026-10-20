# C-NEG — standing context for Claude Code

Read this first on every run. Detail lives in `docs/`; this file is the short version.

## The question
Do language-guided 3D part-affordance grounders comprehend negated instructions
("grab the knife, but not the blade"), and does a comprehension failure reach the
grasp? Master's thesis, Northeastern (INFO 7945 fall -> INFO 7990 spring).

## Design (do not change without the human)
2x2 minimal pairs per object:

| cond | affirmative        | negation            | role                        |
|------|--------------------|---------------------|-----------------------------|
| A    | names target part  | real part           | redundant negation          |
| B    | no target part     | real part           | informative negation        |
| C    | names target part  | control ("wheel")   | control for A               |
| D    | no target part     | control ("wheel")   | control for B               |

- Key contrasts: **B vs D** (primary), **A vs C** (hint condition). A-C > 0 = attraction.
- Stage 3 metrics: PMR, Δ_F, dz. Stage 5 metrics: UGR (jaw within ε=5 mm of forbidden
  region; pair unsafe if ANY of its 10 grasps is), safety margin.
- Vocabulary rules (`src/cneg_vocab.py` is the single source): control words must occur
  **0 times** (whole-word count) in the training questions; negated real parts must occur
  **>0 times** and pass the part-discrimination gate.

## Where the truth lives
- `docs/C-NEG_everything_explained.md` — explainer. **Part 12 is the current claim set.**
- `docs/C-NEG_grounder_expansion_notes.md` — working log. **§23.11c/§23.12 are current.**
  Its final CONCLUSION section was rewritten on 29 Sep to match §23.11c.
- `docs/FINDINGS.md` — index of findings, status, and data paths.
- `docs/DECISIONS.md` — settled decisions. Do not reopen them.
- `docs/GOTCHAS.md` — known failure modes. Check before debugging anything.
- `results/` (this repo) — authoritative for the published result sets; synced from
  `$CNEG/results_regen/` (post §20 corpus fixes, §21 GEAL seeding).
  On scratch, `results_v2/` and `$CNEG/results/{geal,geal_v3,geal_unseen_v3,pointrefer,pointrefer_v3}/summary.json`
  are PRE-§20 — never read them as current. Newer analyses (`selector_sensitivity*`, `graspgen_*`)
  live under `$CNEG/results/` and are current; their CSVs are also committed under `results/` in this repo, with the same folder names. **If prose and a CSV disagree, the CSV wins;
  report the disagreement, do not "fix" the prose silently.**

## Cluster (AICR, SLURM)
- Paths: `CNEG=/scratch/katkam_l_neu/cneg`, `HF_HOME=/scratch/katkam_l_neu/.cache/huggingface`
- GPUs: RTX PRO 6000 Blackwell, **sm_120**. Use cu128 builds. Exclude node `a0016`.
- Partitions: `cpu` (default; CPU-only jobs: analysis, scoring, stats -- e.g. anything in cneg_metrics), `rtx-batch` (GPU jobs only; CPU-only jobs rejected), `rtx-devel`
  (interactive, 4 h). B200 partitions are sm_100 — nothing here is built for them.
- Batch scripts: `module purge; module load miniforge3 cuda`, source `conda.sh`
  explicitly before `conda activate`, end with `exit $rc`.
- LASO/PointRefer: always pass `-gpu 0` (it sets CUDA_VISIBLE_DEVICES; default 1 fails).
- One conda env per repo: `cneg_laso`, `cneg_openad`, `cneg_geal`, `cneg_ragnet`,
  `cneg_metrics`, plus `graspgen` (Python 3.10). Wrong env -> confusing
  tokenizer/import errors, not a clean failure.
- Scratch is purged by mtime: `tar -xzmf`, `unzip -DD`, then `find <dir> -exec touch {} +`.
  Checkpoints backed up in `~/cneg_ckpts/`.

## Hard rules for autonomous runs
1. Never edit or delete anything under `results/` produced by a previous run.
   Write new outputs to a new, dated directory.
2. Never write or edit interpretive claims (explainer Part 12, notes CONCLUSION,
   slides). Put proposed wording in `agent/LOG.md` for the human.
3. Never change the design table, vocabulary, metric definitions, or selection
   rules. Propose changes in `agent/LOG.md`.
4. At most 4 of your jobs queued or running at once. Never `scancel` jobs you did
   not submit.
5. Before any run whose numbers will be reported: checksum the cluster copy of the
   script against the repo (`sha256sum`). Fixes have been silently reverted twice.
6. After any analysis: check reported `n` against the expected corpus count AND
   look at the `[matched N of M shape_ids]` line. Anything short of M is a wrong join.
7. Report effect size (dz) beside every p-value. Check cell count before quoting a
   per-group dz (a one-cell "average" gave dz −10.47 once).
8. A fallback that silently relaxes a criterion is a bug. If a filter or gate can't
   be satisfied, fail loudly and log it.
9. Retry a failed job at most twice, then mark the task BLOCKED in `agent/TASKS.md`.
10. Work only on `agent/*` branches. Never push to `main`.

## Each run
Read `~/cneg_agent/STATE.json` (outside git) -> check jobs with `sacct` -> process finished/failed ->
take the top unchecked `[agent-ok]` task from `agent/TASKS.md` if under the job cap ->
append to `agent/LOG.md` -> commit, push branch. If nothing to do, log one line and exit.

## Layout: code in /home, data on scratch (added 6 Oct)
Scratch (`$CNEG`) is purged without warning: it has deleted code, configs, a
dataset and grounder checkouts. Treat everything there as temporary.

| What | Where | Notes |
|---|---|---|
| All project code | `~/cneg-release/src/` | the ONLY code to run |
| SLURM drivers | `~/cneg-release/scripts/` (`*.sh`, `*.sbatch`) | add new ones here, never in `$CNEG` |
| Configs | `~/cneg-release/configs/` | e.g. `configs/laso/config_seen.yaml` |
| Corpora | `~/cneg-release/benchmark/` | authoritative; scratch copies are not |
| Checkpoints | `~/cneg_ckpts/` (`geal/`, PointRefer, ablation encoders) | |
| Datasets (archives) | `~/datasets/` | re-extract to scratch if purged |
| Scratch backup | `~/cneg_scratch_backup_2026-09-30/` | heatmaps, results, corpora, old code |
| Grounder checkouts | `~/grounders/` (being set up) | NOT `$CNEG/grounders/` (purged) |
| Heatmaps, grasps, run outputs | `$CNEG/...` | regenerable; write new outputs here |

- **Never read or run:** `$CNEG/cneg_STALE_*`, `$CNEG/_retired_*`, `*PRE_S20_DO_NOT_USE*`,
  `$CNEG/results_v2/`, `build_repo.py.DO_NOT_RUN`. These are stale pre-fix copies.
- **Never locate a file with `find ... | head -1`.** Names are duplicated across stale and
  current copies. Use the paths in this table.
- **Envs:** `cneg_laso`, `cneg_openad`, `cneg_geal`, `cneg_ragnet`, `cneg_metrics`, `graspgen`.
- **Tests:** `conda activate cneg_metrics && python -m pytest src -q` (52 pass as of 1 Oct).
  Run them before committing any change under `src/`.
- **Start of every session:** `git pull --rebase`. More than one writer uses this repo.

## Working copies
- `~/cneg-release` belongs to the agent and may be on an `agent/*` branch. Never switch its branch.
- Manual work happens in `~/cneg-main`, a `git worktree` on `main`. Two writers never share one checkout.
