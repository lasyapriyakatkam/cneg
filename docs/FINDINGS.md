# Findings index

This file is status plus pointers only. Numbers live in the source files below. Where prose and a CSV disagree, the CSV wins.
Refs: **E** = explainer, **N** = notes. Status is one of `current`, `revised`, `withdrawn`, or `open`.

| # | Finding (short) | Status | Where written | Data |
|---|---|---|---|---|
| F1 | Negation attraction is real: `pmr_neg > pmr_aff` in all four ablation arms. Direction is consistent; magnitude varies. | current | E 12.1, N §15 | `results/openad_abl_{clip,roberta,bert,minilm}/per_pair.csv` |
| F2 | Encoder family does not explain the magnitude. The ablation gives CLIP +0.04 (null) to BERT −2.18; BERT and RoBERTa differ by 1.8. The founding hypothesis is not supported. | current | E Part 10, N §15 | same as F1 |
| F3 | The effect depends on the affordance and is largest on `contain`: pooled dz −0.661 (PointRefer) / −0.663 (GEAL); mean of per-cell dz −1.33 / −0.90. It does **not** replicate in OpenAD. | current (bounded) | E 7.2, 12.1, N §13, §15 | `[verify: path?]` PointRefer and GEAL v3 per_pair; OpenAD ablation CSVs |
| F4 | Negation reaches the grasp **depending on the selector**. It is absent under ranked and strict-mask selection. It is present under score-proportional selection, with a direction predicted by Stage 3: PointRefer agrees in sign on 7/7 affordances, and `contain` is confirmed four ways. The size at the grasp is 1–5 pp. | **revised 28 Sep** (replaces "absent at action") | E 7.5d, 12.1, N §23.11c | `results/selector_sensitivity/`, `results/selector_sensitivity_geal/`, `results/graspgen_pointrefer/`, `results/graspgen_geal/`, `grasps_graspgen/` |
| F5 | The knife null is **not** a floor effect. With no language, 50% of GraspGen's knife grasps touch the blade; PointRefer's heatmap keeps them off. | revised 28 Sep | E 7.5d, N §23.11c | `results/graspgen_pointrefer/` |
| F6 | Grounding precision matters more than negation. GEAL's knife UGR is 26–43% under every rule, versus 0–1.5% for PointRefer, nearly the same under A and C. That is about 10x any negation effect. | current, **to confirm** | E 12.1, N §23.11c | `results/graspgen_geal/`; confirm using `__aff.npy` |
| F7 | RAGNet/AffordanceVLM-7B is part-blind: mask difference 0.0001–0.0006 across six phrasings. Target negation gives dz +0.04 at n=1,167 (a well-powered null). | current | E 8.1, 12.1, N §6, §8 | probe output is **not persisted** (E 12.2c) |
| F8 | Most published work cannot be evaluated. The survey count is 15: 5 runnable, 8 with no code, 2 data only. | current | E 9.1, N §2, §23.11 | `[verify: path?]` (per-model evidence is still outstanding) |
| F9 | Mug is not special. The seen/unseen test answered nothing (it is confounded). | current | E 8.2, N §10, §13 | — |

## Withdrawn — do not use
- "Negation failures never reach the gripper" / "absent at action" (slides 12, 16, Finding 3). Superseded by F4.
- "Grasp selection is never reached" in **N CONCLUSION**. Rewritten 29 Sep to match F4.
- "The knife is safe because of geometry." Superseded by F5.
- "CLIP-based models are worse at negation." Contradicted by F2.
- The first "`contain` doesn't replicate in OpenAD" run, which came from a wrong-corpus join. F3 uses the corrected values.

## Open
- Why `contain` specifically; why BERT and RoBERTa differ.
- `pour` at Stage 5: away from the forbidden region under the ranked selector (−0.0237, p 0.059), toward it under GraspGen + proportional (+0.011, p 0.016). Likely the selector (N CONCLUSION).
- MiniLM's dz −5 values in the `contain` cells.
- Whether MLLM-based grounders differ; all are closed-source so far.
- LAPD (end-to-end), which has not run yet.

## Not verifiable from the repo (E 12.2c)
Probe outputs, the PointRefer training AUC/IoU log, geometry statistics, GEAL spread diagnostics, audit counts, and the RAGNet source breakdown. These are either printed to stdout or rest on third-party data. There is a task to persist them.
