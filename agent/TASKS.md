# Task queue

Tags:
- `[agent-ok]`: the agent may start the task on its own.
- `[human]`: needs Lasya's decision or review; the agent may only prepare materials.
- `[BLOCKED]`: the agent stopped after 2 retries; see `LOG.md`.

The agent takes the top unchecked `[agent-ok]` task. Source: notes §23.12, §23.11c, E 12.2c.

## Now
- [ ] [agent-ok] **Rescore GEAL knife pairs on the affirmative heatmaps (`__aff.npy`)** to confirm F6. Outputs go to `results/graspgen_geal_aff/<date>/`.
- [ ] [agent-ok] **Generate the data for the Stage 3 vs. grasp-level figure.**
  - One row per (grounder, affordance, selection rule): Stage 3 dz and grasp-level A−C, with p-values.
  - Write the CSV only; no interpretation.
- [ ] [agent-ok] **Persist the probe outputs and geometry checks to `results/`** (E 12.2c). They currently print only to stdout.
- [ ] [human] **Fix slides 12/16 and Finding 3** ("absent at action" → the F4 wording), slide 8 (survey count 15, MLLM qualifier), and slides 9/10 (two slides labelled "Finding 1").
- [x] [human] **Update the notes CONCLUSION to match §23.11c.** (done 29 Sep)

## October–November
- [ ] [human] **Fine-tuning design sign-off:** held-out splits, seeds, cost metric (N §23.10).
- [ ] [agent-ok] **Fine-tuning infrastructure** once the design is signed off: data builder, SLURM script, and a smoke test on one seed.
- [ ] [agent-ok] **Negation operator baseline** on the same benchmark (N §22.3).
- [ ] [agent-ok] **Contested-region mining** using GraspGen natural rates (N §23.3).
- [ ] [agent-ok] **LAPD setup:**
  - Environment and training.
  - 3DAP-vs-LASO overlap check.
  - Discrimination gate.
  - Stop and log results before running Stage 3.
- [ ] [human] **Safe-manipulation vocabulary pass** (N §22.4, §23.7).
- [ ] [agent-ok] **`contain` qualitative figures and multi-view 3D renders** (N §22.6–22.7). Human picks the final figures.
- [ ] [agent-ok] **Find3D smoke test.** Drop it if spconv fails on sm_120.
- [ ] [agent-ok] **Add a minimum forbidden-region size filter** as an option, off by default.
- [ ] OpenKD, only if time remains.

## Waiting on access
- [ ] PartNet (highest value once available).
- [ ] ShapeNetSem (only for ACRONYM validation).
