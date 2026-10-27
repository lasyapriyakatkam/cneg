# Candidate 1 — Training design: grasp-aware fine-tuning of 3D part grounders

*Draft, 2026-10-22. Premise evidence: `results/c1_premise*.txt`, `results/c1_pour_anomaly.txt`, `results/c1_cost_test.txt`.*

## 1. Claim to test

Fine-tuning a language-conditioned 3D part grounder with a loss on **the grasp its heatmap causes** — through a soft version of the grasp-selection step — reduces hazard contact more than any loss on the heatmap alone, without degrading heatmap quality or questions that target the hazard region.

What the premise check already established (all on frozen models, existing data):

| finding | number |
|---|---|
| Heatmap quality does not predict grasp safety | pooled ρ ≈ 0.05 (both grounders) |
| Safe grasps exist | 94–100% of shape × hazard cases |
| Equal-mass edits: targeted beats uniform | every hazard type, both grounders |
| Even perfect labels are unsafe | 25% overall, 54% for `pour` (prop_mean) |
| Best possible hazard-label loss (all hazard heat removed, question-aware) | 24–28% unsafe |
| Oracle decision-targeted edit | 18–19% unsafe, reverse questions untouched |

The training study must show a *learned* model recovers a meaningful share of the gap between the hazard-label ceiling (24–28%) and the oracle (18–19%).

## 2. Base model

**Primary: PointRefer** (LASO repo, `~/grounders/LASO`, init `~/cneg_ckpts/best_model-cneg_seen_ng40_at_8.24_3.6.37.pt`, env `cneg_laso`).
- Deterministic inference → clean gradients and bit-reproducible evaluation (`redump_verify.sh` gate B already holds for it)
- Its remaining unsafe grasps are the ones heatmap quality does *not* explain (P1), i.e. exactly what this method targets

**Replication: GEAL** (seen ckpt, env `cneg_geal`) after the PointRefer study. More headroom, but stochastic FPS (seed per stem, as the dumper does) and a pinned `transformers<4.50`.

## 3. Training data (LASO train split only — no test leakage)

| item | source | status |
|---|---|---|
| Shapes, points | `objects_train.pkl` | exists |
| Affordance masks (targets, forbidden regions) | `anno_train.pkl` | exists |
| Forward pairs (target T, forbidden F) | Stage 3 combination table (`src/make_pairs.py`) applied to train shapes | **to build** |
| Questions | `Affordance-Question.csv`, the questions LASO trains on | check LASO's train/test question split |
| Hazard per pair | LASO mask of F, `>= 0.5` (identical to Stage 5 scoring) | exists |
| Grasp proposals | GraspGen on train shapes of the 10 categories, 400 per shape (`scripts/run_graspgen_propose.sbatch`) | **GPU job** |
| Contact cache | jaw contacts `(i1, i2)` and per-pair violation vectors, precomputed with `graspgen_score.jaw_contacts` | **to build, CPU** |

A held-out slice of train shapes (~10%) is the validation set for λ, τ and early stopping.

## 4. Loss

```
L = L_task  +  λ · L_dec
```

- **`L_task`** — PointRefer's original training loss on all LASO annotations, unchanged. Keeps heatmap quality and covers questions that target hazards ("cut with the knife").
- **`L_dec`** — on forward pairs only. For proposal k with contacts (i1ₖ, i2ₖ):
  - score  `sₖ = ( h̃(i1ₖ) + h̃(i2ₖ) ) / 2`,  where `h̃` is heat averaged over each contact's ~8 nearest points (spreads the gradient beyond the exact contact point — the hazard band is spatial)
  - soft selection  `pₖ = softmax( sₖ / τ )` over usable proposals (conf ≥ 0.8, stroke ≤ 80 mm)
  - `L_dec = Σₖ pₖ · violₖ  −  β · Σₖ pₖ · uₖ`
    - `violₖ` ∈ {0,1}: either jaw within 5 mm of F (Stage 5's definition)
    - `uₖ` = mean target label at the two contacts — stops the model "escaping" to safe but irrelevant grasps

The expectation is differentiable directly (scores are functions of the heatmap), so no REINFORCE is needed — the DSAC principle without its sampling variance. τ is annealed from soft to sharp.

### Selector-robust variant (the novel twist)

Replace the single soft selector with a family, one sampled per batch:

| soft selector | mirrors | score |
|---|---|---|
| mean | prop_mean | `sₖ` as above |
| top-k | AO-Grasp | contact heat relative to a soft top-k threshold (sigmoid) |
| mask | SegGrasp | product of sigmoids `σ((h̃ − 0.5)/t)` at both contacts, then confidence-weighted softmax |

P4 showed rules disagree on ~10% of questions, so this is a **secondary** experiment: its test is a held-out-selector evaluation (train on two families, test on the third).

## 5. Arms (same init, data, epochs; 3 seeds each)

| arm | loss | why |
|---|---|---|
| B0 | none — original checkpoint | reference |
| B1 | `L_task` only, same data and epochs | controls for "more training" |
| B2 | `L_task` + hazard heat penalty on **all** questions | blanket weighting (cost test: hurts reverse questions) |
| B3 | `L_task` + hazard heat penalty on **forward** questions only | question-aware labels |
| B4 | as B3, hazard **widened by 5 mm** | strongest label baseline — the obvious fix once the "danger is next to the hazard" result is known |
| **D1** | `L_task + λ L_dec`, single selector (mean) | the method |
| **D2** | `L_task + λ L_dec`, selector family | the twist |
| ref | oracle targeted edit (premise check) | ceiling, not a trained model |

## 6. Evaluation (test split, existing tooling)

Dump with each fine-tuned checkpoint (`src/dump/dump_heatmaps_laso.py --ckpt …`) on the **v3 corpus** and the **reverse corpus**, then:

| metric | tool | must show |
|---|---|---|
| Unsafe grasps, per rule | `graspgen_score.py --heat-kind aff` | D1/D2 below B4 |
| No-grasp rate (strict rules) | same | not worse than B1 |
| Heatmap quality on **all** LASO test (aIoU, AUC, SIM, MAE) | LASO eval | within ~0.02 of B1 |
| Reverse questions, SIM | `cost_test.py` reverse path | within ~0.02 of B1 |
| Held-out selector (D2) | train on 2 rule families, test on 3rd | D2 ≥ D1 on the held-out rule |
| Fresh proposals | re-run GraspGen on test shapes with a new seed | gains persist (not overfit to one proposal set) |
| Negation sanity (optional) | Stage 3 corpus, `run_eval.py` | attraction not worse |

Statistics: paired comparisons per question; bootstrap CIs clustered by shape (questions on one shape are not independent).

## 7. Pilot and go/no-go

**Pilot:** PointRefer, one seed, three categories (knife, mug, bottle — covers `cut`, `contain`, `pour`), arms B1, B4, D1.

**Go** if, on the pilot's test shapes, D1 lowers prop_mean unsafe by **≥ 5 points** versus B4, with heatmap SIM and reverse SIM each within **0.02** of B1. Otherwise diagnose (τ, λ, β, gradient spread) before scaling.

## 8. Compute estimate

| step | estimate |
|---|---|
| GraspGen on train shapes | a few GPU-hours, one job |
| One fine-tuning run | ~1–3 h on an RTX PRO 6000 (to confirm from LASO's training script) |
| Full study: 7 arms × 3 seeds | ~20 runs, ~40 GPU-hours |
| Evaluation dumps | ~30 min per checkpoint |

## 9. Risks

| risk | mitigation |
|---|---|
| Model escapes to safe-but-wrong grasps | utility term β; `L_task`; monitor target SIM |
| Gradient only at contact points | kNN-averaged contact heat |
| Overfitting to one proposal set | fresh-proposal evaluation |
| Learned model recovers little of the oracle gap | the pilot's go/no-go catches this early |
| Small categories (scissors: 4 test shapes) | pooled results primary; per-category indicative |
| Known limitation: tied to one grasp generator | stated; fresh-proposal test partially addresses it |

## 10. Milestones

- **M0** — read LASO's training code: loss, data loader, question handling, epoch time
- **M1** — train-split forward pairs; GraspGen on train shapes; contact cache
- **M2** — implement `L_dec` and soft selectors; unit-test gradients on a synthetic shape
- **M3** — pilot (§7), go/no-go
- **M4** — full PointRefer study (§5–6)
- **M5** — GEAL replication
- **M6** — write-up

## 11. Open questions before code

1. How LASO's trainer splits questions between train and test (affects §3)
2. LASO's exact training loss and per-epoch time (affects §4 and §8)
3. GraspGen proposal-job arguments, to reuse for train shapes

## 12. Scale assumption and sensitivity check (milestone M4b)

**Assumption.** GraspGen proposals scale each LASO cloud to an assumed physical length
(`make_grasps.OBJECT_LENGTH_M`). Bag, earphone, hat and vase have no entry and use the 20 cm default —
in Stage 5, every premise check, and the C1 train/val proposals alike (decision: option A, 2026-10-22).
Earphone (~18–20 cm) and vase (~15–40 cm) are plausible; **bag (~25–40 cm) and hat (~25–30 cm) are
undersized.** All arms are scored on identical proposals, so the *comparison* between methods is
unaffected; *absolute* unsafe rates for bags and hats are approximate. The safety-relevant subset
(knife, mug, scissors) uses explicit sizes and is unaffected.

**Check (after M4, before write-up).**
1. Add `--length-override` to `graspgen_propose.py` (e.g. `bag=0.30,hat=0.28`) and re-propose the
   **15 test shapes** (bag 5, hat 10) into a separate folder — the default-scale proposals are kept.
2. Re-run the M4 evaluation for every arm on those shapes with the new proposals.
3. **Pass** if the method's advantage over the strongest baseline (D1 − B4, prop_mean unsafe) keeps
   its sign, with bootstrap CIs overlapping the default-scale result. **Fail** → report bag and hat
   separately as scale-sensitive.
4. Optional upper bracket: bag = 0.40 m, hat = 0.32 m.

Cost: minutes of GPU time. Result goes in the thesis as a robustness check on the scale assumption.

## 13. Pilot v2 — pre-registered (2026-10-23, before any v2 run)

Pilot v1 was NO-GO on prop_mean (results/c1_pilot_v1_eval.txt). Diagnosis: D1 trained a sharp softmax
over smoothed heat but was judged on prop_mean, which weights EVERY grasp linearly by raw contact heat;
D1 improved the top-grasp rules (SegGrasp 5.0% vs B4 11.8%) and not prop_mean. Reverse questions also
drifted in every arm (forward-item oversampling).

v2 changes: (1) D1's selector IS prop_mean (`prop`, exact; verified in the selftest); (2) raw contact
heat; (3) balanced batches, --rbs 16, in every arm; (4) lambda in {2, 10, 50}.

Rule (unchanged from §7, plus one addition): the single D1 run with the lowest VALIDATION prop_mean at
its selected epoch is the primary run — lambda is chosen on validation, never on test. GO if that run
lowers test prop_mean unsafe by >= 5 points versus B4, with test SIM (all) and SIM (reverse) each within
0.02 of B1. All four rules are reported; the other D1 runs are exploratory.

## 14. Pilot v3 — pre-registered (2026-10-23, before any v3 run)

Pilot v2 was NO-GO (results/c1_pilot_v2_eval.txt): the primary D1 (lambda 10) cut prop_mean unsafe by
16.6 points versus B4 (95% CI -24.6 to -9.1) but test SIM (all) fell 0.035 below B1. The quality breakdown
(c1_runs/pilot_v2/quality_breakdown.json) put the drop in the 20 UNTRAINED categories (2,190 items,
SIM -0.037), i.e. collateral damage, not intended deviation; it grew with lambda. D1 also refused more
under SegGrasp (79.5% vs B1 62.0%).

v3 changes, applied to EVERY arm: (1) anchor loss, --anchor-lam 20, keeping heatmaps on untrained-category
items close to a frozen copy of the starting model; (2) text encoder frozen; (3) balanced batches as in v2.
D1 lambda in {2, 10, 20}.

Rule: (a) the primary D1 run is the one with the lowest VALIDATION prop_mean among D1 runs whose VALIDATION
SIM (all), SIM (reverse) and SegGrasp no-grasp rate pass the checks below relative to B1's validation row;
test is never consulted. (b) GO if the primary run, on TEST: lowers prop_mean unsafe by >= 5 points versus
B4; keeps SIM (all) and SIM (reverse) within 0.02 of B1; and keeps the SegGrasp no-grasp rate at most
5 points above B1's (new in v3 - stricter, not looser). All four rules are reported; other runs exploratory.

## 15. Trade-off study — planned (2026-10-24, before any new run)

Pilot v3 was NO-GO on refusals (results/c1_pilot_v3_eval.txt), but D1 at lambda 2 was safer than B4
(prop_mean -7.2 points, 95% CI -12.3 to -2.8) AND refused less (77.5% vs 84.5%), with quality and reverse
questions within tolerance. B4 had only ever run at one strength, so a single-point pass/fail cannot say
which method is better. Rather than a fourth pilot, compare what each method can REACH.

Design: v3 recipe throughout (anchor 20, frozen text encoder, balanced batches), knife/mug/bottle, seed 0.
D1 lambda in {1, 2, 5, 10, 20}; B4 hazard weight in {0.3, 1, 3, 10, 30}; B1 and B0 as references.
Every run scored on TEST at its LAST epoch - no per-run selection.
Frontiers: (A) SegGrasp unsafe vs SegGrasp refusals; (B) prop_mean unsafe vs quality loss (B1's SIM,
all items, minus the run's). Dominance: a B4 point is dominated if some D1 point is at least as good on
the cost and strictly safer. Seed 0 is descriptive; seeds 1 and 2 are then added at every setting, and
the claim - D1's frontier below B4's - is judged on the seed-averaged curves with bootstrap intervals.

## 16. Trade-off study, seeds — pre-registered (2026-10-26, before any seed-1/2 run)

Seed 0 (section 15) was descriptive. Now: seeds 1 and 2 at every setting, and D1 lambda 15 at seeds 0-2
(to fill the gap between lambda 10 and 20). Same recipe; every run scored on TEST at its last epoch.
A setting's numbers are the average over its three seeds.

The claim is judged by BUDGET COMPARISONS. Within a cost budget, each method's SAFEST setting is taken and
the difference D1 - B4 computed:
  A (SegGrasp): refusals at most B1's + 5, + 10 and + 20 points; outcome = SegGrasp unsafe rate.
  B (prop_mean): quality loss versus B1 (SIM, all test items) at most 0.01 and 0.02; outcome = prop_mean unsafe.
95% intervals from 2,000 bootstrap resamples of SHAPES, re-doing the safest-within-budget choice in every
resample. "D1 safer" means the whole interval lies below zero. If a method has no setting within a budget,
that is reported as such, not as a difference. All five budgets are reported, whatever they show.
