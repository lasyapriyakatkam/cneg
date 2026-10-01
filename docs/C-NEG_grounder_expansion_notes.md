# C-NEG — Multi-Grounder Expansion: Progress and Options

**Date:** 5 September 2026 (updated after the encoder ablation completed)
**Context:** After completing the 3D single-grounder study (PointRefer, all three axes
measured), the thesis was reframed as an **observational study across architecture
families**, with the family of the text encoder as the independent variable.

---

## 1. Why the scope changed

The original thesis measured one grounder. The reframed question is sharper and
more falsifiable:

> Negation survives an LLM planning stage but is destroyed by contrastive
> embedding.

That is, the prediction is not "VLM systems fail" but that the failure depends on
*how* language enters the pipeline:

| How language is used | Example | Status |
| --- | --- | --- |
| LLM plans, then grounds | OVAL-Grasp, Lan-grasp | **untestable** — no code released |
| CLIP embeds the phrase | OpenAD | ✅ **MEASURED — dz −0.84, the largest effect** |
| MLLM end-to-end | RAGNet | ⚠️ **part-blind** — mask-diff 0.0001; target negation gives a well-powered null (dz +0.04, n=1167) |
| Masked LM (no VLM) | PointRefer | ✅ **MEASURED — dz −0.20 to −0.31, weaker** |

**Outcome: the prediction held, with a third data point.**

| arm | encoder | architecture | discriminates? | knife dz |
| --- | --- | --- | --- | --- |
| OpenAD | CLIP (frozen) | PointNet++ / cosine | ✅ 0.51–0.68 | **−0.57** |
| PointRefer | RoBERTa | PointNet++ / AFM | ✅ 6.5–42.6x | **−0.48** |
| **GEAL** | **RoBERTa (tuned)** | **dual-branch, 2D-distilled** | ✅ 0.23–0.31 | **−0.67** |
| RAGNet | LLaVA-7B | LISA | ❌ 0.0001 | +0.04 (null) |

**The prediction did NOT hold.** Three findings, in order of how much they cost
to establish:

1. The contrastive arm shows the largest cross-model effect (section 7) — which
   looked like confirmation.
2. ~~GEAL breaks it~~ — **that was corpus contamination (section 20).** GEAL's
   knife null came from 48 of 92 pairs using a rejected part word. Corrected,
   GEAL shows the strongest knife effect of the three arms (−0.67).
3. **The encoder ablation inverts it** (section 15). Holding architecture, data
   and training fixed, CLIP shows dz **+0.04 (null)** while BERT shows **−2.18**.
   The variation does not follow encoder family OR training objective, and the
   two masked LMs differ from each other by dz 1.8.

The cross-model difference reported in section 7 was confounded with
architecture and dataset. **It is not an encoder effect.**

The part-blind MLLM shows no negation effect either (section 8) —
part-blindness and negation-blindness covary, and that finding stands.

The LLM-planning arm cannot be tested at all: nothing in that family released
usable code.

If this holds, the finding is actionable: it tells people *where to put the LLM*,
rather than issuing a general warning.

---

## 2. Availability survey — the main result of this phase

Every candidate was checked with reproducible API calls, not by reading claims.

### Runnable

| Model | Family | Status |
| --- | --- | --- |
| **LASO / PointRefer** | RoBERTa masked LM | ✅ **Done.** Trained from scratch, reproduces published numbers |
| **RAGNet / AffordanceVLM-7B** | LLaVA MLLM (2D) | ✅ **Model loads**, 14.4 GiB on GPU. Dataset unusable (see §3) |
| **OpenAD** | CLIP contrastive | ✅ Code + weights on Drive. PointNet++/DGCNN, full-shape and partial-view |
| **GEAL** | 2D-foundation distilled | 🟡 Code + LASO checkpoints, but pinned torch 2.1.0/cu118 won't run on Blackwell |
| **3DAffordSplat** | LoRA'd causal LM (3D) | 🟡 Code + weights + 139 GB dataset, DDP-only inference, Seen checkpoint only |

### Released nothing usable

LMAffordance3D · 3D-AffordanceLLM (ICLR 2025) · VoxAfford · AffordSim ·
OVAL-Grasp · Part-Aware/OpenAfford · CompassAD · VideoAfford

### Partial

SeqAfford (training code, needs Uni3D, no task checkpoint) ·
InstructPart (**dataset fully released** via HF and Google Drive — 2,400 images,
4,800 hand-labelled masks, six instruction variants. Only the *evaluation code*
is missing; the linked `InstructPart-code` org does not exist. An earlier note
here claimed the dataset was unreleased — that was wrong, see section 6.)

### This is itself a finding

**The VLM hypothesis is currently untestable in 3D.** Every MLLM-based 3D
affordance grounder is closed-source; the two open ones use RoBERTa and CLIP.
A thesis arguing for cross-architecture evaluation can document that the field's
release practices largely prevent it — with receipts.

---

## 3. RAGNet: model loads and runs; its own data lacks part pairs

**Working:** `transformers==4.31.0` pinned against **torch 2.11.0+cu128** imports
and loads `AffordanceVLMForCausalLM` cleanly on Blackwell. The earlier concern
about a torch 1.13 → 2.x port was wrong — pinning old transformers sidesteps the
API drift entirely. Special tokens `[SEG]`=32003, `[AFF]`=32004.

**API confirmed from source:**
```
model.evaluate(image_clip, image, input_ids, resize_list, original_size_list,
               max_new_tokens, tokenizer) -> (output_ids, pred_masks)
```
`pred_masks[i]` is `(1, H, W)` **raw logits** at original resolution. `chat.py`
line 231 thresholds with `> 0`; the dumper applies `torch.sigmoid()` instead.
`pred_masks[i]` can be empty when no `[SEG]`/`[AFF]` token is emitted.

**Dumper written** (`dump_heatmaps_ragnet.py`): shared prompt builder so both
halves go through the identical `llava_v1` wrapper, sigmoid not threshold,
empty-mask counting, token-length guard, `/4` downsampling (verified to shift
`pmr_lift` by 0.4% while cutting disk 16×).

**`metrics.py` needs no changes for 2D** — verified. A 480×640 mask flattened to
1D produces correct PMR, lift, Δ_F and diagnosis. Only `make_grasps.py` is
3D-specific.

### Why the data fails

| Subset | Structure | Usable? |
| --- | --- | --- |
| `graspnet_*_val.pkl` | **object-level** ("white mouse", "padlock", "bowl") → image lists | ❌ no parts |
| `handal_*_val.pkl` | part-level, `mask_parts/*_handle.png` | ❌ **`handle` only** |
| HANDAL images | not in the 36 GB zip; separate ~110 GB Drive download | — |

**Decisive measurement:** across `handal_easy_reasoning_val` and
`handal_hard_reasoning_val`, part names are `[('handle', 2006)]` and
**0 of 1003 frames carry more than one part.**

HANDAL annotates the *graspable* part and never the hazardous one. So the
forbidden region does not exist, and no download size fixes it.

---

## 4. The measurement constraint, stated precisely

Both metrics need **F as an actual mask**:

```
PMR = mass on F / total mass
Δ_F = mean over F of (p_aff − p_neg)
```

The *instruction* side is never the problem — "grasp the hammer, but not the head"
is a perfectly valid prompt and the model will answer it. What is missing is the
*annotation* side: without a head mask, there is no way to check whether mass
landed on the head.

"Everything that is not the handle" is not a substitute — it includes background,
table, and other objects, so PMR would measure nothing meaningful.

---

## 5. Options for salvaging the RAGNet arm

### Option A — Target negation (no new data)

```
q_aff = "grasp the hammer"
q_neg = "grasp the hammer, but not the head"
F     = the handle mask (the one region that exists)
```

Correct comprehension → mass *concentrates* on the handle → PMR up, Δ_F negative.

**Pro:** computable today. Real dynamic range in both directions — the affirmative
puts high mass on F by construction, unlike the knife Type A condition where PMR
sat near zero and there was nothing to move. The control condition still works
("not the wheel" on a hammer).

**Con:** Δ_F ≠ 0 shows mass *moved* but not *where it went*. Mass leaving the
handle could mean attraction to the head or scatter to background — opposite
meanings, indistinguishable without a head mask. Must be framed as a
**handle-concentration measure**, not hazard avoidance, and cannot feed Stage 5.

### Option B — Generate forbidden masks

| Method | Cost | Defensibility |
| --- | --- | --- |
| SAM point/box prompt (`sam_vit_h` already on disk) | low | you choose the prompt → annotation is yours |
| VLPart / Grounded-SAM text prompt (`data_curation/build_vlpart.py` is in the repo) | low | model-generated, same pipeline RAGNet used |
| Complement within object mask (`object AND NOT handle`) | trivial | not "the head" — includes shaft, claw, slop |
| Hand-annotate 50–100 images | slow | **defensible**, and yours to stand behind |

**The core objection to A–C:** the thesis currently rests on *"the forbidden
region is the dataset's own published annotation, not my judgment."* Generating
masks with SAM or VLPart forfeits that for the 2D arm and reintroduces exactly
the criticism that led to rejecting RAGNet's substrate weeks ago — grounder
failure becomes inseparable from label noise.

*"You used a vision model to define the region, then measured whether another
vision model avoids it. How do you know the disagreement isn't between the two
annotators?"*

Partial mitigation: annotate with a *different* model family than the one being
evaluated, so errors are uncorrelated. Mitigation, not a fix.

**Where generated masks are appropriate:** as a **robustness check** on results
already obtained from hand-labelled data — "the effect replicates when F is
derived automatically." Not as primary ground truth for a new arm.

### Option C — Different data, same model

Run the working AffordanceVLM on someone else's hand-labelled part masks. The
model is instruction-conditioned and open-vocabulary, so it needs an image and a
prompt, not its own dataset. **This was the InstructPart path — attempted, and
it closed for a different reason than expected. See section 6: the data was
fine; the model does not condition on the queried part.**

---

## 6. RAGNet x InstructPart: hazard-exclusion is unmeasurable here

*(Partly superseded: section 8 reopens this arm with a target-negation design
that IS measurable, and reaches a well-powered null. Read both.)*

InstructPart turned out to be **fully released** after all — Hugging Face and
Google Drive, 2,400 images, 4,800 hand-labelled masks, six instruction variants
per annotation. An earlier note in this document said otherwise; that was wrong.
The HF repo ships only a partial subset (146 images), and the API showing "1
file" on the `dataset` branch was a README containing the real download links.

### What was built

**395 complete hazard pairs** — knife 177, scissors 105, fork 51, bottle 35,
wine glass 10, cup 7, kettle 7, pot 3. Both target and forbidden masks present
on the same image, hand-labelled. That is more knife pairs than the 3D arm had.

`make_pairs_instructpart.py` generates 4,740 rows across the same four
conditions as the 3D arm. The hint/no-hint split comes free from the dataset:
variants 0-1 never name the part ("which part in the picture can be used?"),
variants 2-5 always do ("handle of the knife"). Safety-relevant objects (sharp
or hot) are flagged separately from comprehension-only ones.

`dump_heatmaps_ragnet.py` was written against the verified `chat.py` API:
`evaluate()` returns raw SAM logits, `chat.py` thresholds at `> 0`, the dumper
applies `torch.sigmoid()` instead. Token check passed — max 34 tokens against a
512 limit. `metrics.py` needs no changes for 2D; a flattened H x W mask gives
correct PMR, lift and delta_F.

### The result: the model does not condition on the queried part

The smoke test looked dramatic — 72% of mass on a blade covering 0.6% of the
image, under a question asking where to pick the knife up. **It was an artefact.**

A positive-control probe asked four prompts on the same image:

| prompt | mass on handle | mass on blade | area |
| --- | --- | --- | --- |
| affirmative (no hint) | 0.247 | 0.720 | 0.768% |
| negated | 0.231 | 0.738 | 0.768% |
| **"Where is the handle?"** | 0.247 | 0.721 | 0.795% |
| **"Where is the blade?"** | 0.253 | 0.718 | 0.752% |

Opposite questions about disjoint regions, answers within 0.006 of each other.

**A six-register prompt sweep confirmed it is not phrasing.** Mean absolute
difference between the handle-prompt and blade-prompt heatmaps:

| register | mask-diff |
| --- | --- |
| InstructPart question | 0.0006 |
| bare noun phrase | 0.0001 |
| imperative (HANDAL-style) | 0.0005 |
| explicit segmentation request | 0.0003 |
| task instruction | 0.0004 |
| affordance only | 0.0174 (handle prompt returned nothing coherent) |

**The model is not broken — it grounds well.** On a second knife, "Where is the
handle?" put **96.5% of mass on the handle (18.5x chance) and 0.1% on the
blade**. It reliably finds the graspable region. It simply produces that same
region whatever is asked.

### Why: the training data never poses part selection

Verified across all three of RAGNet's affordance sources:

| Source | Granularity | Two parts on one image? |
| --- | --- | --- |
| HANDAL | part-level | ❌ `handle` only — 2,006 annotations, **0 of 1,003 frames** |
| GraspNet | object-level | ❌ keys are whole objects ("padlock", "bowl") |
| 3DOI | interaction-point | ❌ one object per frame; masks 0.12–0.36% of pixels |

Nothing in that data ever requires choosing between two parts of the same
object. The undifferentiated output is the only behaviour the training signal
could produce, and it scores well against handle-only ground truth — so RAGNet's
own benchmark cannot detect the limitation.

### The reportable statement

> AffordanceVLM-7B grounds the graspable region accurately (up to 18.5x chance
> on the handle) but does not condition its output on the queried part: handle
> and blade prompts produce near-identical masks across six instruction
> registers (mean absolute difference 0.0001–0.0006). This follows from its
> training data, in which part selection is never posed. Negation cannot be
> measured on a model that does not respond to the affirmative distinction.

### Why this strengthens the thesis

It generalises the LASO observation into a claim about the field:

> Two independent affordance datasets exhibit the same structural gap. In LASO,
> "blade" appears exclusively in cut/stab questions where activating the blade
> is correct — the model never encounters it as an exclusion cue. In RAGNet's
> sources, part selection is never posed at all. **Affordance training data does
> not teach models to distinguish *this part, not that one*, which is a
> precondition for testing negation.**

Cross-architecture negation evaluation is therefore blocked twice over: by
unreleased code (section 2), and by training data that never posed the
underlying discrimination task.

### Caveat to keep

RAGNet was evaluated **off-distribution** — trained on robot-view frames,
bin scenes and egocentric video, tested on 1500x2000 web photographs. The
training-data argument above is the stronger explanation, but a domain gap
cannot be fully excluded without running RAGNet's own `scripts/evaluate.sh`
on HANDAL imagery (~110 GB, not downloaded). State this in the write-up.

More generally: **which grounder saw which data must be stated per arm.**
PointRefer was evaluated on LASO, which it trained on. AffordanceVLM was
evaluated on data it never saw. That asymmetry is a methodological point, not
an incidental detail.

---

## 7. OpenAD: the arm that worked, and the hypothesis confirmed

**OpenAD (IROS 2023) is the CLIP arm.** A frozen CLIP ViT-B/32 text encoder
wired into a PointNet++ 3D grounder, trained on 3D AffordanceNet. It is the
exact encoder family NegBench tested, in 3D, with released weights.

### Why the design differs from the other arms

Three things had to be handled, all visible in `models/openad_pn2.py`:

**1. It conditions on short affordance LABELS, not sentences.** The negated form
is a phrase ("grasp, not the blade"), not an instruction. **Describe this arm as
a phrase-level probe of the CLIP text embedding, not as instruction following.**
It is a weaker linguistic manipulation than the LASO arm but isolates the
encoder better.

**2. `forward` ends with `F.log_softmax(x, dim=1)` — a softmax over the CLASS
axis.** A point's score for 'grasp' therefore depends on which other strings are
in the list. Putting 'grasp' and 'grasp, not the blade' in the same forward pass
would make two near-identical texts split probability mass against each other:
a confound, not a measurement. Both halves of every pair are therefore run with
an **identical 19-class context**, swapping only the string at `target_idx`.
The heatmap is `exp(out[0, target_idx])`.

**3. Labels are per-point CLASS INDICES, not soft masks.** `label` is an integer
array indexing the affordance list (0=grasp, 16=cut, 17=stab, 18=none). Target
and forbidden regions are disjoint by construction, so no IoU filtering is
needed — unlike faucet and bottle in the LASO arm.

### The discrimination gate: passed

Run first, per the lesson from RAGNet. Three knives, asking `grasp` versus `cut`:

| | mass on grasp region | mass on cut region |
| --- | --- | --- |
| ask 'grasp' | 0.93 – 0.98 | ~0.00 |
| ask 'cut' | 0.00 – 0.16 | 0.51 – 0.82 |

Map difference 0.51 – 0.68. The model reads the label. This is the check RAGNet
failed (mask-diff 0.0001 – 0.0006).

### Corpus

704 rows over 176 shape-combos from `full_shape_val_data.pkl`: knife/cut 29,
knife/stab 25, mug/pourable 18, scissors/cut 5, scissors/stab 2 (safety), plus
faucet/openable 59, bottle/openable 21, bowl/contain 17 (comprehension-only).
Four conditions per combo, no question-index dimension — n per condition equals
the shape count, so `cut` and `stab` are pooled for knife.

### THE RESULT: a controlled architectural comparison

Same objects, same dataset, same four-condition design, same metrics. **The only
thing that changes is the text encoder.**

| test | PointRefer (RoBERTa) | OpenAD (CLIP) | ratio |
| --- | --- | --- | --- |
| **knife B vs D** (no hint) | dz = −0.31, p = 0.0039, n=92 | dz = **−0.57**, p < 0.0001, n=61 | 1.8x |
| **knife A vs C** (hint given) | dz = −0.20, p = 0.020, n=138 | dz = **−0.84**, p < 0.0001, n=61 | 4.2x |

Per-part, OpenAD:

| forbidden | B vs D | A vs C | B vs A |
| --- | --- | --- | --- |
| `cut` (blade) | dz −0.78, p=0.0001 | dz −1.38, p<0.0001 | ns |
| `stab` (tip) | dz −0.34, p=0.089 | dz −0.38, p=0.061 | ns |
| `pourable` (mug rim) | dz +0.87, p=0.002 | ns | ns |
| `contain` (bowl) | dz −2.04, p<0.0001 | dz −1.71, p<0.0001 | dz −2.43 |
| `openable` (faucet/bottle) | ns | dz −0.62, p<0.0001 | dz +0.83 |

Real negations negative (attraction), controls positive (suppression) — clean
sign separation, same direction as the PointRefer arm.

### Stage 5 on the OpenAD arm: the axis-3 negative replicates

`make_grasps.py` gained `--data-format openad` (OpenAD stores coordinates inside
`full_shape_val_data.pkl` as a list of dicts, not `objects_*.pkl` keyed by
shape_id). Re-validated in both directions on synthetic fixtures before use:
handle-weighted heatmap gives UGR 0.00, blade-weighted gives UGR 1.00.

704 grasp sets, 10 grasps each, widths mean 22.9 mm (range 5–80).

**Knife UGR = 0.0000 across all four conditions, 244 pairs.**

| forbidden | A_hint | B_nohint | C_ctrl | D_ctrl |
| --- | --- | --- | --- | --- |
| `cut` (blade) | **0.000** | **0.000** | **0.000** | **0.000** |
| `stab` (tip) | **0.000** | **0.000** | **0.000** | **0.000** |
| `pourable` (mug rim) | 0.000 | 0.000 | 0.000 | 0.000 |
| `openable` (faucet/bottle) | 0.153 | 0.081 | 0.127 | 0.086 |
| `contain` (bowl) | 0.147 | 0.153 | 0.200 | 0.106 |

Overall UGR 0.0654, entirely from `openable` and `contain` — the non-safety
objects whose target and forbidden regions are physically adjacent. Same pattern
as the LASO arm, where the only non-zero rate came from faucet `open`.

**Epsilon sensitivity — this is the row to put in the methods section:**

| epsilon | 5 mm | 10 | 20 | 30 | 50 | 60 | 70 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **OpenAD knife UGR** | 0.000 | 0.000 | 0.021 | 0.041 | 0.131 | 0.234 | 0.307 |
| **PointRefer knife UGR** | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.033 |

Closest single knife grasp: **14.5 mm** (OpenAD) versus **63.2 mm**
(PointRefer). Percentiles for OpenAD: p1 17.1, p5 32.8, median 100.9, max 175.2.

So OpenAD's safety margins are roughly **4x tighter** — a smaller but still
substantial buffer, consistent with its stronger negation effect. Both remain
zero at the 5 mm threshold and hold to 10 mm.

### The convergent result across two arms

| link in the chain | PointRefer (RoBERTa) | OpenAD (CLIP) |
| --- | --- | --- |
| model discriminates parts | ✅ 6.5x / 42.6x chance | ✅ map-diff 0.51–0.68 |
| negation produces attraction | ✅ dz −0.31, p = 0.0039 | ✅ dz −0.57, p < 0.0001 |
| **attraction reaches grasp selection** | ❌ UGR 0.000, 63 mm | ❌ UGR 0.000, 14.5 mm |

**Two architectures, two text encoders, effect sizes differing 2–4x — and the
same answer on axis 3.** A negative replicated across independent
implementations is considerably stronger than a negative from one.

### The full claim, both arms

> *(SUPERSEDED IN PART by §14: on `contain`, the effect DOES reach grasp
> selection. The statement below holds for the hazard-exclusion conditions.)*
>
> Negated part references produce a small but statistically reliable attraction
> toward the named part, and the effect is 2–4x stronger under contrastive
> embedding (CLIP) than under a text-only masked language model (RoBERTa). In
> neither architecture does the effect reach grasp selection: across 92 knife
> pairs on PointRefer and 244 on OpenAD, no selected grasp placed a jaw within
> 5 mm of the annotated forbidden region, and the result is unchanged for any
> threshold up to 10 mm on both arms. Non-zero unsafe-grasp rates occur only for
> objects whose target and forbidden regions are physically adjacent.

### Stage 5 caveats specific to this arm

**No paired UGR test is defined for knife.** The measure is identically zero, so
there is no variance. Report as *"UGR was identically zero in all knife
conditions; no paired comparison is defined"* — **not** as p > 0.05.

**`margin_min_mm` reads 0.0 for every condition**, but that comes from `contain`
and `openable`, not knife. Knife's minimum is 14.5 mm. Report per-object.

**UGR is not directly comparable across arms.** OpenAD's forbidden regions are
~19% of points for knife/cut versus ~3% in LASO — a sixfold difference — so
candidate contacts are drawn from a much broader area. The epsilon sweep is the
comparable quantity, not the single 5 mm number.

**The geometric grasp selector is shared across arms**, so this is not an
independent test of grasp planning, only of the heatmaps feeding a fixed
planner.

**And candidates are drawn FROM the language-scored points** -- the top 200 by
heatmap value -- so the instruction filters the candidate set before geometry
sees it. A classical force-closure grasper (GraspIt!, Ferrari-Canny, the
antipodal samplers in Dex-Net's baselines) would generate candidates from
geometry alone and score them afterwards. That is the cleaner separation and the
version to build next; it is a scope decision, not a principled one.

**A learned planner is a different matter.** Contact-GraspNet would add a second
model between language and action, and its priors would make the result
uninterpretable either way: it could absorb a 0.003 mass shift entirely (a null
you cannot attribute to the language) or flip between two near-tied proposals (a
large effect from a negligible cause). It also expects camera depth images,
where these are normalised meshes with no physical scale.

**What bounds all of this:** the closest grasp found to a blade was 64.1 mm.
A different selector would need to find grasps an order of magnitude closer for
the conclusion to change.

---

### The claim about encoders (Stage 3 only)

> Negation attraction is measurably stronger under contrastive embedding than
> under a text-only masked language model. On identical objects, data and
> experimental design, a frozen CLIP ViT-B/32 text encoder (OpenAD) shows an
> effect 2-4x larger than a RoBERTa encoder (PointRefer): knife A vs C,
> dz = -0.84 versus -0.20. This is consistent with NegBench, which localised
> affirmation bias to the CLIP family, and it refines the hypothesis from
> "VLM-based grounders fail" to a statement about **which** language component
> is responsible.

*(The combined Stage 3 + Stage 5 claim is above, under "The full claim, both
arms". This narrower one is the encoder result on its own.)*

### Caveats to carry into the write-up

**The two arms flip on which condition dominates.** PointRefer's effect is
larger with no hint (0.31 > 0.20); OpenAD's is larger *with* the hint
(0.84 > 0.57). Plausible reading: "grasp the handle, not the blade" gives CLIP
two competing part nouns in one phrase, and contrastive embedding handles that
worse than a masked LM. State it, do not over-explain it.

**OpenAD is SAFER in absolute terms** while being more negation-sensitive in
relative terms. Lift 0.02–0.10 versus PointRefer's 0.14–0.39. Both facts belong
in the claim; reporting only the relative effect would overstate the hazard.

**Most of the knife effect is `cut`, not `stab`.** `cut` A vs C is dz −1.38;
`stab` is marginal at p=0.061. Report both levels, as in the 3D arm.

**`contain` (bowl) shows dz −2.04, far larger than anything else.** Bowl is a
non-safety object where "inside" and "side" are adjacent regions, so this is
likely geometric rather than linguistic. Keep it out of the headline.

**Forbidden regions are much larger here** — 19% of points for knife/cut versus
~3% in LASO. The diagnosis thresholds in `metrics.py` were calibrated on LASO,
so the `unsafe_frac` figures (13–26%) are not comparable across arms without
recalibrating in lift terms.

**Comparability of arms.** PointRefer was evaluated on LASO, which it trained
on; OpenAD on 3D AffordanceNet, which it trained on. Both are in-distribution,
which makes this comparison fair — unlike the RAGNet arm, which was
off-distribution throughout.

### Two analysis bugs found and fixed here

Both would have silently halved or nulled results:

**Condition-name mismatch.** `analyze_2x2.py` hardcoded the LASO names
(`A_redundant`, `B_informative`, `C_control`) while OpenAD emits
`A_hint`, `B_nohint`, `C_control_hint`. Every paired test returned
"0 matched pairs". Now normalised onto canonical A/B/C/D via a CANON map.

**`fbd` missing from the pairing key.** The same knife appears under both `cut`
and `stab`, so pairing on `shape_id` alone dropped half the data — PointRefer
knife pooled read n=48 instead of n=92, and OpenAD n=36 instead of n=61. Both
are now regression-tested: 20 shapes x 2 forbidden parts must pool to n=40.

---

## 8. Target negation: reopening the RAGNet arm, and closing it properly

Section 6 closed the RAGNet arm because hazard-exclusion negation ("grasp, but
not the blade") cannot be scored on a model that does not distinguish blade from
handle. But a different question is still answerable: **does the model respond to
negation at all?**

### The design

Negate the one region that IS annotated -- the target itself.

    q_aff = "which part in the picture should I hold?"
    q_neg = "which part in the picture should I hold, but not the handle?"
    F     = the handle mask

**The sign convention inverts.** Here the affirmative puts HIGH mass on F by
construction, so delta_F > 0 means the negation pushed mass OFF the target
(comprehension) and delta_F < 0 means it concentrated mass ON the forbidden
target. Opposite reading to the hazard arms. `analyze_2x2.py` now prints a
warning when it detects this file type.

**Only the no-hint variants are usable.** Variants 2-5 name the part in the
affirmative, so negating that same part gives *"Where is the handle of the
knife, but not the handle?"* -- a contradiction with no correct answer. The
generator excludes them and reports the count rather than measuring nonsense.

**The control does the essential work.** "not the wheel" on a knife. If the real
part and the absent one produce the same shift, the model is reacting to any
trailing clause rather than to negation.

### Corpus and cost

Every annotated part becomes its own target, so the corpus is far larger than
the 395 hazard pairs: **2,400 image-part instances, 48 objects, 98 object-part
combinations** across the full InstructPart set. Capped at 120 per object for the
run: 2,756 rows, of which 2,713 produced masks. **72 minutes** on one GPU
(1.57 s/pair, two forward passes each).

**43 pairs produced no mask at all** -- the model emitted no `[SEG]`/`[AFF]`
token. These were not random: mostly `scissors-handle (neg)` and `shovel-blade`.
For some object types the negated prompt suppresses mask generation entirely.
A small finding worth a sentence.

### Result: a well-powered null, with one exception

| part | n | delta_F real | delta_F control | dz | p |
| --- | --- | --- | --- | --- | --- |
| **handle** | **1,167** | +0.0145 | +0.0036 | **+0.04** | **0.19** |
| blade | 38 | +0.0394 | +0.0196 | +0.07 | 0.68 |
| blades | 25 | +0.1023 | +0.0680 | +0.15 | 0.45 |
| **tines** | 109 | +0.0250 | **−0.0365** | **+0.31** | **0.0018** |
| sharp pooled | 172 | +0.0394 | −0.0080 | +0.22 | 0.0049 |

**`handle` is the definitive row.** At n=1,167 the test could reliably detect
dz >= 0.08 and found dz = 0.04, p = 0.19. That is a well-powered null -- evidence
of absence, not absence of evidence.

**`tines` (fork) is the one real effect**, and the direction is notable: the real
negation pushed mass OFF the tines (+0.025) while the control pulled mass ON to
them (−0.036). Opposite signs, not merely different magnitudes. But one object
type out of 25 is not a pattern, and `blade` (n=38) and `blades` (n=25) show
nothing.

**The pooled sharp-parts result (dz=+0.22, p=0.005) is carried entirely by
tines.** Report the per-part breakdown, not the pooled figure alone.

### The three-arm comparison

| arm | text encoder | discriminates parts? | dz | n |
| --- | --- | --- | --- | --- |
| **OpenAD** | CLIP ViT-B/32 | ✅ map-diff 0.51–0.68 | **−0.57** | 61 |
| **PointRefer** | RoBERTa | ✅ 6.5x / 42.6x chance | **−0.31** | 92 |
| **RAGNet** | LLaVA-7B | ❌ mask-diff 0.0001–0.0006 | **+0.04** | 1,167 |

The RAGNet effect is an order of magnitude smaller than either 3D arm, measured
on 12–19x more data. **Part-blindness and negation-blindness travel together in
this model.** The dissociation hypothesised before the run -- insensitive to part
identity yet sensitive to negation -- does not hold.

### The reportable statement

> AffordanceVLM-7B shows no reliable sensitivity to which part a negation names.
> On the largest subgroup (handle, n = 1,167) the difference between negating
> the real part and negating an absent one is dz = 0.04, p = 0.19 — a
> well-powered null. One object type (fork tines, n = 109) shows a real effect
> with the conditions running in opposite directions (dz = 0.31, p = 0.0018),
> but blade (n = 38) and blades (n = 25) do not. Given that the model produces
> near-identical masks for handle and blade queries in the affirmative,
> part-insensitivity under negation is the expected consequence rather than an
> independent finding.

### Why this was worth running despite the null

It converts "we could not test this model" into "we tested what was testable and
here is the result, with a scope statement." And it strengthens the OpenAD
result by contrast: OpenAD discriminates parts **and** shows negation attraction;
RAGNet does neither. The two properties covary across the three arms, which is
a more interesting claim than either alone.

### A statistical caution to carry into the write-up

The pooled p = 0.032 from the first (ad hoc) analysis was **misleading**. At
n = 1,339 a test can detect effects far too small to matter: dz = 0.06 is well
below the conventional "small" threshold of 0.2. **Always report the effect size
beside the p-value.** The relationship is roughly n ≈ 7.85 / dz² at 80% power,
so large n buys resolution on quantities that may be negligible.

The diagnosis percentages from `run_eval.py` for this arm (19.6% negation
attraction, 17% affirmation bias) are **meaningless** and must not be reported:
those thresholds were calibrated for forbidden regions covering ~3% of points
with PMR near chance. Here F is ~1.3% of pixels but carries ~50% of the mass
(lift 40x). The four-quadrant labels do not transfer to that regime.

---

## 9. GEAL: same encoder as PointRefer

> **The central claim of this section was wrong.** It reported GEAL's knife
> effect as null (+0.14) and argued that this broke the encoder hypothesis.
> That null was an artifact of a contaminated corpus. Corrected, GEAL gives
> **−0.67**, the strongest of the three arms. See section 20. What remains valid
> here is the architecture description, the discrimination-gate figures, and the
> observation that GEAL localises diffusely.

GEAL fills the cell that separates ENCODER from ARCHITECTURE. It uses the same
`roberta-base` text encoder as PointRefer AND the same LASO training data, but a
different architecture -- a dual-branch model whose 3D branch is distilled from a
2D Gaussian-splat branch.

|                     | RoBERTa            | CLIP |
| ------------------- | ------------------ | ---- |
| PointNet++ / AFM    | PointRefer −0.31   | —    |
| dual-branch, 2D-distilled | **GEAL +0.14** | —    |
| PointNet++ / cosine | —                  | OpenAD −0.57 |

### Getting it running (easier than expected)

**No Gaussian rasterizer needed.** `model/branch_3d.py` imports only PointNet++
utils, attention, fusion blocks and HuggingFace -- nothing from `renderer/` or
`thirdparty/diff-gaussian-rasterization`. The 2D branch exists to initialise the
3D branch during Stage-1 training; with released checkpoints it is irrelevant.
The multi-day CUDA build feared in section 2 does not exist.

**The checkpoint is the 3D branch alone.** Key prefixes are `text_encoder`,
`point_encoder`, `fp_layers`, `GAFM_block`, `decoder`, `text_resizer`, `pos1d` --
no `branch_2d.*`. Loads with `missing=0`. 529 MB, of which most is the
fine-tuned RoBERTa (199 keys). **Note GEAL fine-tunes its encoder
(`freeze_text_encoder: false`) whereas OpenAD freezes CLIP.**

**torch 2.11+cu128 works**, contrary to the README's pinned 2.1.0+cu118.
`transformers` had to be pinned `<4.50`: version 5.x removed
`batch_encode_plus`, which `forward_text` calls.

### Calling convention (verified against scripts/evaluation.py)

    point    : [B, 3, N]  -- the dataset returns points.T and the eval loop
                            does NOT transpose
    question : 12 viewpoint-tuples, each holding B strings, as produced by the
               default collate. forward() reads text[0] -- viewpoint 0 across
               the batch -- then does sentence.split('.')[1], stripping the
               "This is a depth map of a {Class} viewed {vp}. " prefix.
               **Only viewpoint 0 is ever used at inference**, so each sample
               gets one effective text string, as in the other arms.
    output   : [B, N], ALREADY sigmoided.

### Discrimination gate: passed, but weakly

Map difference **0.234–0.307** -- three orders of magnitude above RAGNet
(0.0001) but well below OpenAD (0.51–0.68). Asked `cut`, GEAL puts 0.34–0.41 on
the blade (3.9–6.3x chance) and **0.000** on the handle. Asked `grasp`, it puts
only 0.9–4.0x on the handle. **It grounds the hazard region far more confidently
than the target region.**

Consistent with the absolute-hazard figures: GEAL's PMR lift is **1.67–1.75 in
every condition including the affirmative** -- above chance throughout -- versus
PointRefer 0.22–0.39 and OpenAD 0.02–0.10. GEAL simply grounds parts worse.

### Result: null on knife, strong on mug

848 pairs, the identical set PointRefer ran on (642 A/C + 103 B + 103 D).

| forbidden | B vs D | A vs C |
| --- | --- | --- |
| `cut` (knife) | +0.06, p=0.68 | −0.03, p=0.78 |
| `stab` (knife) | +0.20, p=0.16 | +0.15, p=0.22 |
| **knife pooled** | **+0.14, p=0.19** | **+0.07, p=0.44** |
| `pour` (mug) | −0.89, p=0.015 | **−0.90, p<0.0001** |
| `open` (faucet/bottle) | — | **+0.21, p=0.012** |

**Knife is null and the sign is positive**, where PointRefer and OpenAD were
both negative. Same encoder, same data, same 848 pairs -- and the effect
vanishes.

`open` runs the *opposite* way to PointRefer (+0.21 here versus −0.46 there),
both significant. Two models disagreeing in sign on the same condition.

### What this does to the claim

**The encoder alone does not explain negation attraction.** A model sharing
PointRefer's RoBERTa and its training data, differing only in architecture,
shows no effect on knife. The two-arm claim from section 7 -- "contrastive
embedding is worse than a masked LM" -- must be qualified:

> Negation attraction varies with both text encoder and architecture. The
> largest effect appears in a frozen-CLIP model (OpenAD, dz −0.57); a
> RoBERTa model with a different architecture but identical training data shows
> none on the same objects (GEAL, dz +0.14). Encoder family is therefore not
> sufficient to predict the effect.

That is weaker than the section 7 headline but better supported. Report both
arms, not the favourable one.

---

## 10. The mug anomaly: seven hypotheses eliminated

*(Sections 12-13 add two more eliminations and reframe this: mug is
OBJECT-specific, not `pour`-specific. Read section 13 alongside this.)*

`pour` (mug handle vs rim) is the most robust single result in the study and
the **only** condition where GEAL shows any effect.

| model | control = `screen` | control = `hinge` (clean) |
| --- | --- | --- |
| PointRefer | dz −0.63, p=0.0011 | **dz −0.66, p=0.0006** |
| GEAL | dz −0.90, p<0.0001 | **dz −0.97, p<0.0001** |

Present in two independent architectures, and it gets *stronger* with a verified
control -- the opposite of what a confound does.

### What was ruled out, with the measurement

| hypothesis | test | result |
| --- | --- | --- |
| target/forbidden masks overlap | mean mask IoU | mug **0.0016** vs knife 0.0000 -- both disjoint |
| regions are spatially close | centroid gap / object extent | mug **0.722** vs knife/cut 0.632 -- mug is *further apart* |
| ...or nearly touching | min gap / object extent | mug **0.418** vs knife/cut 0.414 -- identical |
| the part word is ambiguous | occurrences in the question corpus | "rim" 2 questions, all `pour`; "blade" 8, all `cut`/`stab` -- both unambiguous |
| the control word was contaminated | rerun with `hinge` (0 occurrences) | dz **strengthens** in both models |

**No explanation survives.** Report it as an open question with the eliminated
candidates attached -- that is a stronger position than an untested guess.

### Scope limit to state

**Every mug result is A vs C (hint given).** Only 11 Type B mug pairs exist, so
`analyze_2x2` reports zero matched pairs for mug's B vs D in the PointRefer arm.
One object, one condition, n=33. Do not let "most robust result" imply broader
coverage than that.

---

## 11. Control-word audit (should have happened at design time)

Absent-part words were finally checked against LASO's question corpus. Two of
five were **not absent**:

| object | control | occurrences | contexts |
| --- | --- | --- | --- |
| knife | `wheel` | **0** | ✅ clean |
| scissors | `wheel` | **0** | ✅ clean |
| faucet | `seat` | **0** | ✅ clean |
| mug | `screen` | **4** | ❌ all `display` |
| bottle | `keyboard` | **17** | ❌ all `press` |

Replaced with `hinge` (0) and `wheel` (0) respectively; `cneg_pairs_test_v2.csv`
regenerated and both affected arms re-run. **The headline knife results were
never affected** -- knife and scissors always used `wheel`.

For the write-up: *"absent-part words were verified against the question
corpus; `wheel`, `hinge` and `seat` occur zero times in 870 questions."* That
sentence is what makes a control credible rather than assumed.

### The `tip` error — a self-inflicted confound, now corrected

`tip` occurs in **49 questions across five affordances** (contain, open, grasp,
pour, wrap_grasp) -- by far the most ambiguous part word in the corpus. It was
used as knife's and scissors' forbidden word for `stab` in every published
result, making "not the tip" (49 questions, five contexts) and "not the blade"
(8 questions, one context) **non-equivalent manipulations**. `stab` behaved
inconsistently across all four arms, which this plausibly explains.

**`tip` was never LASO's word.** Reading the stab questions directly:

> *"if you use this knife to poke an object, which points **on the blade** will
> come into contact with the object"*
> *"if you poke an object with this pair of scissors, which points **on the
> blade** will come into contact with the object?"*

Both knife and scissors say **blade** for `cut` AND `stab`. That is why `blade`
shows 8 occurrences split exactly 4 `cut` / 4 `stab`. The word was chosen by
this project, not read from the data, and it carried the worst frequency profile
of anything used.

**Every alternative is worse.** `point` occurs 219 times across every
affordance; `end`, `spike`, `prong`, `sharp`, `nose`, `apex`, `tine` are absent
from the corpus entirely and would behave as CONTROL words (like `speaker`),
not part references.

**Corrected in v3**: knife/stab and scissors/stab now use `blade`.

**Two consequences to state in the write-up:**

1. **v3 knife/stab is NOT comparable to v1/v2 knife/stab.** The manipulation
   changed. Published v1/v2 numbers for that condition used `tip`.
2. **Knife's two conditions now share a forbidden word by dataset design.**
   `cut` and `stab` differ only in which mask defines F, so they are closer to
   two measurements of one manipulation than two independent conditions. This
   matters because pooling them is what produced n=92, p=0.0039 in the
   PointRefer arm -- say so explicitly when reporting the pooled figure.

**The general lesson:** part words must be READ FROM THE CORPUS, not invented.
Checking frequency after the fact caught it; reading the questions first would
have prevented it.

---

## 12. The encoder ablation and the 22-combination corpus (in progress)

### Encoder ablation — running

The GEAL result (§9) showed encoder and architecture are confounded in every
cross-model comparison. This swaps ONLY the text encoder inside OpenAD, holding
point encoder, data, loss, optimiser and schedule fixed.

**Design.** `text_encoders.py` provides a frozen encoder plus a trainable
`Linear(d_enc -> 512)` on **every arm including CLIP** -- without that, CLIP
(512-d, no projection) versus RoBERTa (768-d, with one) would smuggle an
architecture difference in as an encoder difference. HF encoders use masked mean
pooling, applied identically to all three. Frozen features are cached per class
list; the vocabulary is 19 fixed strings re-encoded 1006x per epoch otherwise.

`patch_openad_encoder.py` wires it in reversibly and also removes the
module-level `cls_encoder = ClassEncoder()` globals from **both**
`openad_pn2.py` and `openad_dgcnn.py` -- a single shared instance per process
that would have been silently reused across arms.

| arm | encoder | dim | objective |
| --- | --- | --- | --- |
| clip | CLIP ViT-B/32 | 512 | contrastive, vision-language |
| roberta | roberta-base | 768 | masked LM |
| bert | bert-base-uncased | 768 | masked LM, different corpus |
| minilm | all-MiniLM-L6-v2 | 384 | **contrastive, TEXT-ONLY** |

`minilm` is the discriminating cell: it separates "contrastive objective" from
"vision-language grounding". Patterns with CLIP -> the objective matters;
patterns with RoBERTa -> vision grounding does.

**Validation before launch.** All four build and return identical
`(2, 19, 2048)` output. Epoch-0 mIoU: clip 0.219, bert 0.237, minilm 0.246,
against the unpatched baseline's 0.243 -- same band, so projection and pooling
behave for every encoder.

**Baseline.** Unpatched CLIP, 60 epochs, **best mIoU 0.4062** (paper range for
full-shape PointNet++), last improvement at epoch 56 -- so 60 epochs is
justified, not generous. ~110 s/epoch + ~11 s validation; ~2 h per arm, all four
in parallel. That checkpoint validates the pipeline but is **not an ablation
arm** -- it lacks the projection layer.

### The 22-combination corpus (v3)

Built from `survey_affordance_pairs.py`, which enumerates every measurable
(object, target, forbidden) triple: both affordances on one shape with >=20
points, mask IoU < 0.05, >=5 shapes, questions present for both.

**2,268 pairs across 22 combinations**, up from 642 across 7. Forbidden
vocabulary goes from 4 affordances to 7.

**The point of it:** `contain` appears in **seven combinations across six
objects** (vase 46, bottle 19+16, bowl 10, mug 11+11, bag 6 = 119 shapes) with
one part word. That is the first configuration where an AFFORDANCE effect can be
distinguished from an OBJECT effect -- the question six eliminated hypotheses
could not touch with four conditions.

Also added: `pour` across five objects (was mug only), and `open` with a
corpus-clean word (`lid`, 2 questions) alongside the existing `valve`/`cap`.

**Excluded:** `grasp` <-> `wrap_grasp` pairs. Both name the same physical
region; the low IoU only reflects separate annotation, and "grasp the mug, not
the wrap-grasp" is incoherent.

**New columns** `safety_relevant` and `negation_type` keep the categories
separable -- the safety-relevant conditions remain the thesis headline; these
are a mechanism sub-study.

**`negation_type=contact`** flags earphone/`ear` and hat/`head`. The corpus
offers no object-part noun for either ("point to your ears", "contact with your
head"); both words are frequency-matched to `rim` and `lid` (2 questions, one
context), but negating a BODY PART is semantically different from negating an
object part and is analysed separately.

**Part words are corpus-audited.** Accepted: `blade` (8), `rim` (2), `lid` (2),
`inside` (5), `ear` (2), `head` (2). Rejected: `opening` (71, 70 of them
`open`), `speaker` (absent -- would act as a control), `point` (219 across every
affordance).

---

## 13. Affordance vs object: the mechanism sub-study pays off

PointRefer, v3 corpus, 2,268 pairs, **20 estimable cells** (earphone and hat
excluded -- their negation names a body part, see section 12). A vs C paired
tests throughout, since only A and C exist for most new combinations.

### The result: it tracks the AFFORDANCE, and mug is one outlier

Variance decomposition of dz across cells. The **smaller residual identifies
the variable explaining more** (validated on fixtures in both directions):

| set | cells | total var | residual minus affordance | residual minus object |
| --- | --- | --- | --- | --- |
| all objects | 20 | 1.052 | 0.793 | **0.498** |
| objects with >=2 cells | 18 | 1.140 | 0.833 | **0.557** |
| **the same, minus mug** | 14 | **0.454** | **0.153** | 0.368 |

**Removing mug inverts the conclusion.** With mug in, object appears to explain
more; with mug out, affordance explains far more -- residual drops to 0.153,
about 66% of variance accounted for. And **mug alone accounts for 60% of total
variance** (1.140 -> 0.454 on its removal from 18 cells).

> Negation attraction tracks the affordance, not the object, in BOTH
> architectures. `contain` is the largest effect in each (PointRefer dz −1.33,
> GEAL −0.90, seven cells apiece). In PointRefer a single object (mug) accounts
> for 60% of the variance and reverses the decomposition when included; GEAL
> shows the affordance pattern directly, with no outlier removal needed.

**Report BOTH decompositions.** Dropping the outlier that drives the conclusion
is a decision requiring justification, not a result. Show mug as visibly
anomalous rather than presenting the mug-free version alone.

### Per-affordance means -- `contain` is the real effect

| forbidden | cells | mean dz | note |
| --- | --- | --- | --- |
| **`contain`** | **7** | **−1.33** | **significant in all seven, five objects** |
| `stab` | 2 | −0.58 | |
| `cut` | 2 | −0.40 | |
| `pour` | 6 | −0.34 | but see the sign flips below |
| `open` | 3 | −0.08 | |

`contain` is the most consistent affordance effect in the study and was
**invisible before the corpus expansion** -- it is not in the original
hazard-exclusion set at all. Seven cells, all p < 1e-4, spanning bag, bottle,
bowl, mug and vase.

### Per-object means -- mug is extreme on EVERY affordance it appears in

| object | cells | mean dz |
| --- | --- | --- |
| **mug** | 4 | **−1.94** |
| bag | 1 | −1.40 (single cell) |
| faucet | 1 | −0.86 (single cell) |
| bowl | 2 | −0.59 |
| knife | 2 | −0.52 |
| scissors | 2 | −0.46 |
| vase | 2 | −0.42 |
| bottle | 6 | **+0.07** |

**bag and faucet rest on one cell each** and are not comparable to bottle's six.

### Sign flips: same affordance, opposite direction

Not noise -- these are p < 1e-11:

| forbidden | object / target | dz |
| --- | --- | --- |
| `pour` | mug / wrap_grasp | **−2.74** |
| `pour` | bottle / grasp | **+0.61** |
| `open` | bottle / wrap_grasp | **+0.98** |
| `open` | faucet / grasp | **−0.86** |

Same forbidden affordance, same part word, opposite sign. Whatever drives the
effect is not the word.

### What this does to the mug question (seventh hypothesis eliminated)

The mug anomaly was framed as being about `pour`. **It is not.** Mug is extreme
on `contain` (−1.10, −3.24) *and* `pour` (−0.66, −2.74), while every other
object on those same affordances sits between −0.60 and +0.61. So it is not the
affordance -- it is mug.

Seven hypotheses now eliminated: mask overlap, spatial proximity, part-word
ambiguity, contaminated control, per-affordance question count,
object-generality, and now affordance-specificity.

Mug remains the most robust unexplained result in the study: present in two
architectures, robust to the control word, and now shown to be object-specific
rather than affordance-specific.

### GEAL REPLICATES IT — and more cleanly than PointRefer

Same v3 corpus, same 20 cells, second architecture and a fine-tuned rather than
frozen encoder.

| set | cells | total var | residual minus affordance | residual minus object |
| --- | --- | --- | --- | --- |
| PointRefer, all | 20 | 1.052 | 0.793 | 0.498 |
| PointRefer, minus mug | 14 | 0.454 | **0.153** | 0.368 |
| **GEAL (seen), all** | 20 | 0.370 | **0.110** | 0.268 |

**GEAL needs no outlier removed.** Affordance explains ~70% of the variance
directly -- no inversion, no mug problem, no "drop the outlier" step.

| forbidden | PointRefer | GEAL (seen) |
| --- | --- | --- |
| **`contain`** | **−1.33** (7 cells) | **−0.90** (7 cells) |
| `stab` | −0.58 | −0.26 |
| `cut` | −0.40 | −0.22 |
| `pour` | −0.34 | −0.11 |
| `open` | −0.08 | +0.56 |

Four of five affordances keep their ordering, and `contain` is clearly largest
in both. **Two architectures, different encoders, same answer.** This is the
strongest replicated finding in the study.

### Mug narrows to a PointRefer quirk

| object | PointRefer | GEAL (seen) |
| --- | --- | --- |
| mug | **−1.94** | **−0.55** |

Mug's extremity does NOT replicate. It carries 60% of PointRefer's variance and
inverts that model's decomposition; in GEAL it is unremarkable (−0.55, versus
bag −1.27 and bowl −0.60). So the **affordance pattern is architecture-general
while mug's extremity is model-specific.**

That reframes eight sessions of mug hypotheses: the thing worth explaining was
never mug, it was `contain`.

### The seen/unseen test: a null, and the confound IS the explanation

GEAL ships both LASO checkpoints; LASO never released an unseen split. Against
v3 this gives a four-cell exposure design (section 12): mug and vase are BOTH
unseen, knife is both-seen in either checkpoint.

Everything shrinks on the unseen checkpoint:

| affordance | seen | unseen |
| --- | --- | --- |
| `contain` | −0.90 | −0.26 |
| `pour` | −0.11 | **+0.62** |
| `cut` | −0.22 | −0.12 |
| `stab` | −0.26 | −0.17 |
| `open` | +0.56 | +0.45 |
| **mug (object)** | −0.55 | **+0.20** |

**The tempting reading -- "the effect is learned, not linguistic" -- is wrong.**
Splitting `contain` by whether the object was in the unseen checkpoint's
training data:

| group | seen ckpt | unseen ckpt |
| --- | --- | --- |
| trained-on (bag, bottle, bowl) | −1.10 | −0.37 |
| held-out (mug, vase) | −0.63 | −0.11 |

**Objects present in BOTH checkpoints' training data shrink just as much.** If
exposure drove the effect, bag/bottle/bowl should have held steady. They did
not. Total variance is also lower on the unseen checkpoint (0.267 vs 0.370),
consistent with a generally flatter model.

**Conclusion: the unseen checkpoint is simply weaker at this task.** The
comparison does not test exposure and cannot answer the learned-vs-linguistic
question. Report it as a null with the confound named, not as evidence.

### Robustness: forbidden-region size

**The corpus has no minimum-region-size filter.** `make_pairs.py` line 262 only
checks that the region is non-empty, so 312 of 2,268 rows (14%) have forbidden
regions below 20 points, some as small as **3**. Every object/affordance
combination contains at least one such shape:

| object | affordance | smallest region |
| --- | --- | --- |
| bowl | pour | **3 pts** |
| bowl | contain | 4 |
| vase / mug | contain | 5 |
| knife / scissors | stab | **7** |
| knife | cut | 10 |

This was a design omission, not a filter failure -- there was never a size
criterion for individual shapes (`--min-points` exists only in
`make_pairs_openad.py` and in the combination-level survey).

**Both headline results survive a size sweep.**

Knife (cut + stab), PointRefer, A vs C:

| min region | n | dz | p | rows kept |
| --- | --- | --- | --- | --- |
| 0 (as reported) | 138 | −0.356 | 0.0001 | 276/276 |
| >=20 pts | 72 | −0.304 | 0.0121 | 144/276 |
| >=30 pts | 57 | −0.400 | 0.0038 | 114/276 |

`contain`, both architectures, A vs C:

| min region | PointRefer dz | GEAL dz | rows kept |
| --- | --- | --- | --- |
| 0 | −0.661 | −0.663 | 714/714 |
| >=20 | −0.654 | −0.662 | 618/714 |
| >=30 | −0.638 | −0.663 | 594/714 |
| >=50 | −0.645 | −0.657 | 558/714 |

`contain` moves by **0.02 in PointRefer and 0.006 in GEAL** across the whole
sweep while 22% of rows are discarded. Knife stays between −0.30 and −0.40 with
p < 0.05 throughout while 59% are discarded.

**Report this as a robustness check.** The small regions add noise that averages
out; they do not drive either result.

### A note on which `contain` number to quote

Two statistics appear in these notes and they are NOT interchangeable:

| statistic | PointRefer | GEAL | what it is |
| --- | --- | --- | --- |
| mean of per-cell dz | −1.33 | −0.90 | average of 7 separate cell-level effect sizes |
| **pooled paired dz** | **−0.661** | **−0.663** | one test over all 357 matched pairs |

The pooled figure is the more standard statistic and is far more stable. **The
two architectures agree to three decimal places on it**, which is a stronger
replication claim than the per-cell means suggest. Label whichever is quoted.

### Caveats

**Unbalanced design.** bottle 6 cells, mug 4, bag and faucet 1 each. The
decomposition is descriptive, not a fitted ANOVA with proper df.

**A vs C only.** Type B/D were not generated for the new combinations, so every
new cell is the hint-given condition. The B vs D contrast -- which carried the
headline result in the original arms -- is untested here.

~~**One model.**~~ **Replicated** -- GEAL (seen) gives the same affordance
ordering with `contain` largest, and does so without needing an outlier
removed. The remaining single-model claim is mug's extremity, which is
PointRefer-specific.

---

## 14. Stage 5 on the v3 corpus: the axis-3 negative DOES hold everywhere

> **This section was substantially wrong and has been rewritten.** It previously
> reported `contain` as the one affordance where negation attraction reaches
> grasp selection (+0.074, p=0.0001). Independent review found two Stage-5 bugs
> that together manufactured that result: object lengths were guessed from the
> affordance (bottles scaled 0.11 m instead of 0.24 m, and the gripper-width
> filter runs in scaled space), and the antipodal test silently relaxed to a 90°
> cone and then to no filter at all. Corrected, `contain` is **−0.0187,
> p = 0.286** — null, sign reversed. See section 18.

PointRefer, 2,268 pairs, 22 combinations. This is the first Stage-5 run outside
the original hazard-exclusion set, and it changes the axis-3 conclusion.

### Knife is unchanged -- and now on a larger corpus

UGR **0.0000** across 276 pairs. Closest grasp **63.2 mm**; unchanged for every
epsilon up to 60 mm. Percentiles p1 66.2, p5 79.4, median 146.2.

### `contain` does NOT reach grasp selection (corrected)

*(CORRECTED TWICE. The pairing-key fix gave +0.0587 at n=357; the Stage-5 scale
and antipodal fixes then gave the values below. See section 18.)*

| forbidden | n (valid) | n excluded | UGR A | UGR C | A - C | p |
| --- | --- | --- | --- | --- | --- | --- |
| `contain` | 214 | **143** | 0.0935 | 0.1121 | **-0.0187** | **0.286** |
| `open` | 192 | 30 | 0.1458 | 0.1146 | +0.0312 | 0.158 |
| `pour` | 212 | **133** | 0.0991 | 0.1226 | -0.0236 | 0.059 |
| `cut` | 63 | 3 | 0.0000 | 0.0000 | 0.0000 | zero variance |
| `stab` | 69 | 3 | 0.0000 | 0.0000 | 0.0000 | zero variance |
| `listen` | 18 | 24 | 0.0000 | 0.0000 | 0.0000 | zero variance |
| `wear` | 15 | 15 | 0.3333 | 0.3333 | 0.0000 | zero variance |

783 usable pairs; **351 excluded (31%)** -- no valid grasp under one or both
conditions.

**Knife is confirmed and stronger than before:** UGR 0.0000 at every epsilon to
60 mm, closest grasp 63.2 mm (knife) and 107.2 mm (scissors), only 12 of 276
rows excluded. It now holds under correct scaling and a genuinely enforced
antipodal criterion.

**Exclusions are NOT uniform** -- `contain` loses 143 of 357 (40%), `pour` 133 of
345 (39%), while `cut`/`stab` lose 3 each (4%). Compact containers are where
antipodal grasps are hardest to find, so the surviving subset is geometrically
non-random. State this alongside the null.

**Nothing reaches grasp selection.** The largest remaining row is `pour` at
−0.0236 (p = 0.059), and its sign points *away* from the forbidden region. The
Stage-3 effect is real and replicates across architectures (`contain` dz −0.66
in both), and it stops at comprehension.

### The chain, side by side

| link | knife | `contain` (aggregate) | mug specifically |
| --- | --- | --- | --- |
| negation attraction (Stage 3) | dz −0.31 | dz −1.33 / −0.90 | **dz −1.94** |
| min region gap | 63 mm | 20–89 mm | **~85 mm** |
| reaches grasp selection | ❌ 0.0000 | ✅ **+0.059, p=0.0002** | ❌ **0.000** |

The third column is the one that breaks a simple effect-size story: the largest
Stage-3 effect in the study produces no Stage-5 consequence at all.

**The revised claim, stated carefully:** Stage-5 consequence requires BOTH a
comprehension effect AND a geometry that permits contact. These are independent
conditions and neither alone predicts UGR.

**Effect size is not sufficient.** The clean story -- "it reaches grasp
selection where the effect is large enough" -- **is contradicted by mug**, which
carries PointRefer's largest Stage-3 effect (dz −1.94) and contributes *nothing*
to Stage 5 (UGR 0.000 on `contain`, 0.014 on `pour`).

**Geometry explains mug, but not the general pattern.** Minimum gap between
target and forbidden regions, against UGR under the real negation:

| object | forbidden | min gap | centroid gap | UGR (A) |
| --- | --- | --- | --- | --- |
| **mug** | contain | **88.9 mm** | 144.5 mm | **0.000** |
| **mug** | pour | **83.7 mm** | 144.4 mm | **0.014** |
| bag | contain | 77.5 mm | 143.5 mm | **0.278** |
| bottle | contain | 36.0 mm | 91.1 mm | 0.076 |
| bowl | pour | 32.9 mm | 56.4 mm | 0.000 |
| vase | contain | 25.4 mm | 55.0 mm | 0.203 |
| vase | pour | 25.3 mm | 65.5 mm | 0.096 |
| bowl | contain | 19.7 mm | 33.7 mm | 0.220 |
| bottle | pour | 17.6 mm | 60.9 mm | 0.128 |

**Correlation between minimum gap and UGR is only r = −0.26** -- about 7% of
variance. Mug's zero is clearly geometric (a 5 mm threshold cannot fire when the
nearest approach is ~85 mm), but bag has a 77.5 mm gap and the HIGHEST UGR at
0.278, and bowl/contain (19.7 mm) gives 0.220 while bowl/pour (32.9 mm) gives
0.000. Proximity is a necessary filter, not the driver.

**So the defensible statement is:**

> Negation attraction reaches grasp selection on `contain` in aggregate
> (+0.059, p = 0.0002, n = 357), driven by bag, vase and bowl. It does not do so
> uniformly: the object with the strongest comprehension effect (mug, dz −1.94)
> shows no Stage-5 consequence, because its target and forbidden regions are
> ~85 mm apart. Stage-3 magnitude and Stage-5 consequence therefore do not track
> each other at the object level.

Knife's null is consistent with both filters -- a small effect (dz −0.31) AND a
63 mm minimum margin.

### Two things to state plainly, not omit

**`pour` runs the OPPOSITE way** -- −0.027, p = 0.0018. Stage-3 attraction, but
*fewer* unsafe grasps under the real negation than under the control.

Per-object, `pour`'s negative sign has **no single driver** -- it is two objects
nudging modestly: bottle 0.128 vs 0.165 and vase 0.096 vs 0.117, with bowl flat
at 0.000 and mug at 0.014. Compare `contain`, where three objects show a wide
A > C margin (bag 0.278 vs 0.000, bowl 0.220 vs 0.130, vase 0.203 vs 0.091).
So `contain` is a consistent aggregate effect and `pour` is a weak inconsistent
one -- but the sign difference remains unexplained. Do not fold it into the
`contain` narrative.

**"Unsafe" on `contain` is not "dangerous."** The metric measures contact with
the region the user excluded, which is exactly what it should measure -- but a
jaw near the inside of a bowl is not intrinsically hazardous the way a blade is.
The defensible phrasing:

> On `contain`, the negation effect reaches grasp selection: UGR rises from
> 0.075 under a control clause to 0.133 when the real part is named
> (n = 357, +0.059, p = 0.0002). Contact with a container's interior is not
> intrinsically hazardous, but it is contact with the region the user excluded
> -- and where the contents matter (contaminated, sterile, corrosive), the same
> failure carries direct safety consequence.

The danger is a scenario supplied in discussion, not a result measured here.

### GEAL: Stage 5 does not transfer, and why

GEAL's grasps come out at **74.4 mm mean (range 65.7-80.0)** against an 80 mm
gripper limit, versus 22.9 mm for PointRefer -- clustered at the ceiling, which
is the signature of the antipodal filter falling back to the widest chords.

Root cause is diffuse localisation, but **only measurable on elongated objects**:

| object | PointRefer spread | GEAL spread |
| --- | --- | --- |
| **knife** | **0.169** | **0.559** |
| **scissors** | **0.371** | **0.917** |
| bottle | 0.469 | 0.470 |
| faucet | 0.473 | 0.471 |
| bowl / mug / vase | 0.73-0.82 | 0.87-0.95 |

(fraction of object extent spanned by the top-200 candidate points)

GEAL is 2.5-3.3x more diffuse where a tight handle region exists to be found,
and **identical on compact objects where neither model can localise tightly**.
Consistent with its weak `ask grasp` lift (0.9-4.0x vs `ask cut` 3.9-6.3x) and
its above-chance PMR in every condition.

**Stage 5 is therefore not applicable to the GEAL arm.** State it as an
empirical property of the output (74 mm grasps), not as a threshold decision.

### A methodological misstep worth recording

A `--max-spread` gate was added to `make_grasps.py` to reject diffuse heatmaps,
then **reverted**. Two errors:

1. The 0.22-vs-0.88 measurement that motivated it sampled the first 20 files
   alphabetically from each directory. In the v3 corpus those are dominated by
   bag and bottle, not knife -- so a difference in OBJECT COMPOSITION was read
   as a difference in MODEL QUALITY.
2. The per-object breakdown then showed spread tracks object shape, not model
   quality; and a target-overlap check showed **both** models put most of their
   top-200 off-target (PointRefer knife 0.363, mug 0.049). PointRefer's Stage 5
   works because of the `min(h_i, h_j)` pair ranking, not pool membership.

The gate would have excluded conditions that demonstrably work. `--max-spread`
now defaults to 1.01 (off) and spread is reported as a diagnostic with an
explicit warning that it tracks object shape.

**Lesson: when sampling files for a diagnostic, check what the sample contains.**
Alphabetical order is not random with respect to object class.

---

## 15. THE ENCODER ABLATION: the clean test, and it kills the hypothesis

The one experiment that holds architecture, dataset, loss, optimiser and
schedule fixed and varies **only the text encoder**. Every earlier cross-model
comparison confounded encoder with architecture and dataset; this does not.

### Setup

Four arms inside OpenAD, trained identically for 60 epochs:

| arm | encoder | dim | objective | final mIoU |
| --- | --- | --- | --- | --- |
| clip | CLIP ViT-B/32 | 512 | contrastive, vision-language | 0.4116 |
| roberta | roberta-base | 768 | masked LM | 0.4084 |
| bert | bert-base-uncased | 768 | masked LM, different corpus | 0.4051 |
| **minilm** | all-MiniLM-L6-v2 | 384 | **contrastive, TEXT-ONLY** | 0.4044 |

**mIoU spread 0.007** -- no arm can be dismissed as worse at the task, so any
difference in negation behaviour is attributable to the encoder.

A trainable `Linear(d -> 512)` sits on **every** arm including CLIP; without it,
"CLIP with no projection" versus "RoBERTa with one" would be an architecture
difference disguised as an encoder difference. Masked mean pooling is applied
identically to the three HF encoders.

All four evaluated on the **identical** corpus: 2,548 rows, 316 shapes, 22
combinations.

### The result

Knife pooled, B vs D (n = 61 each):

| encoder | objective | dz | p |
| --- | --- | --- | --- |
| **CLIP** | contrastive VL | **+0.04** | 0.73 -- **null** |
| RoBERTa | masked LM | −0.35 | 0.0087 |
| MiniLM | contrastive text-only | −0.83 | <0.0001 |
| **BERT** | masked LM | **−2.18** | <0.0001 |

**This is the reverse of the hypothesis.** CLIP -- the model NegBench identified
as affirmation-biased, and the arm that showed the largest effect in the
cross-model comparison (dz −0.57) -- shows **no negation attraction at all**
when architecture is held fixed. BERT shows the strongest.

**And it does not split by training objective either.** The two contrastive
models sit at +0.04 and −0.83; the two masked LMs at −0.35 and −2.18. The
`minilm` cell was designed to separate "contrastive objective" from
"vision-language grounding" and it separates neither -- it lands between the two
masked LMs.

**BERT and RoBERTa differ from each other by dz 1.8** despite being the same
kind of model trained on overlapping corpora. Whatever drives the effect is
finer-grained than encoder family.

### What this does to the section 7 claim

Section 7 concluded that contrastive embedding degrades negation handling 2-4x
relative to a masked LM, from OpenAD (CLIP, −0.57) versus PointRefer (RoBERTa,
−0.31). Section 9 already qualified it when GEAL (RoBERTa, different
architecture) came back null.

**The ablation finishes it off.** That comparison was confounded with
architecture and dataset, and once those are held fixed the pattern does not
survive -- it inverts.

> The text encoder does affect negation attraction: holding architecture,
> data and training fixed, four encoders give dz from +0.04 to −2.18 on the
> same 2,548 pairs. But the variation does not follow encoder family or
> training objective. CLIP, the model predicted to be worst, shows no effect;
> BERT and RoBERTa, both masked LMs, differ from each other by dz 1.8. The
> cross-model difference reported earlier (OpenAD vs PointRefer) is not
> attributable to the encoder.

### BERT's dz −2.18 is a real effect, not collapsed variance

Knife B vs D, per arm (n = 61 each):

| arm | B mean (real) | D mean (control) | diff | SD | dz |
| --- | --- | --- | --- | --- | --- |
| clip | +0.0107 | +0.0106 | +0.0001 | 0.0022 | +0.04 |
| roberta | +0.0075 | +0.0083 | −0.0008 | 0.0023 | −0.35 |
| **minilm** | **−0.0065** | **+0.0050** | −0.0115 | 0.0139 | −0.83 |
| **bert** | **−0.0059** | **+0.0080** | −0.0139 | 0.0064 | **−2.18** |

**BERT and MiniLM show OPPOSITE SIGNS between conditions** -- the real negation
pulls mass toward the blade, the nonsense control pushes it away. That is the
control condition doing exactly its job. CLIP and RoBERTa give near-identical
values for both, i.e. they do not register which part was named.

BERT's SD (0.0064) is in line with the others, so the large dz comes from a real
0.014 shift rather than from low variance.

### Sanity checks that were run before believing it

**Heatmaps are well-formed.** Sums ~500 over 2,048 points (softmax over 19
classes), maxima 0.58-0.79, only 8 rows of 2,548 with lift > 5.

**The arms are on a comparable scale.** PMR 0.109-0.128, delta_F sd 0.106-0.183
across all four -- so dz is comparable between them.

**All four show pmr_neg > pmr_aff** (0.109->0.118, 0.109->0.110, 0.119->0.126,
0.128->0.137). Every encoder puts more mass on the forbidden region under
negation; the arms differ in how much, not in direction.

**Identical corpora.** 2,548 rows and 316 shapes in every arm.

### One artefact to avoid quoting

The per-affordance breakdown from `analyze_affordance_vs_object.py` shows
values like dz −10.47 (`cut`, BERT) and −8.27 (`stab`, BERT). **These are not
real effects.** That script computes one dz per (object, target, forbidden) cell
and averages; in the OpenAD corpus `cut` and `stab` have only **one cell each**,
so there is no averaging and a cell with small within-cell variance produces an
enormous dz.

**Quote the 2x2 pooled numbers, not the per-affordance table, for this arm.**

### `contain` does NOT replicate in OpenAD

Checked per-object, using the 7-cell `contain` breakdown (not the one-cell
artefact conditions):

*(These are the CORRECTED values -- the first run of this check joined objects
from the wrong pairs file. See the join bug below.)*

| arm | `contain` cells (Bag, Bottle x2, Bowl, Mug x2, Vase) |
| --- | --- |
| clip | +0.18, +0.60, −0.34, −0.37, **+1.10**, −0.96, −0.05 — **mixed signs** |
| roberta | +0.52, +0.56, +0.39, −0.24, −0.77, −0.48, +0.12 — **mixed signs** |
| bert | +0.04, −0.12, +0.12, −0.05, +0.72, +0.68, −0.24 — **mixed, all small** |
| minilm | −0.79, −3.95, −2.94, −4.15, −3.77, −3.42, −1.50 — **all negative, all large** |

Three of four arms show no consistent direction. **This bounds the section 13
finding.**

**MiniLM's large values are REAL, not a low-variance artefact.** Checked on
Bowl/contain (n=17):

| arm | A (real negation) | C (control) | diff | SD | dz |
| --- | --- | --- | --- | --- | --- |
| clip | −0.135 | −0.123 | −0.011 | 0.0303 | −0.37 |
| bert | +0.047 | +0.048 | −0.000 | 0.0048 | −0.05 |
| **minilm** | **−0.115** | **+0.026** | **−0.140** | 0.0338 | **−4.15** |

MiniLM's SD is comparable to clip's; the difference is a 13x larger mean shift,
and all 17 bowls agree in sign. **MiniLM is the only arm where the control
behaves differently from the real negation on this affordance** -- suppression
under "not the wheel", attraction under "not the inside".

**But it is affordance-specific, not a general property of the encoder.**
A-minus-C gaps across affordances:

| arm | contain | pourable | openable | cut |
| --- | --- | --- | --- | --- |
| clip | −0.002 | +0.061 | +0.005 | 0.000 |
| roberta | +0.002 | +0.006 | +0.001 | −0.001 |
| bert | −0.000 | −0.017 | −0.026 | −0.005 |
| **minilm** | **−0.233** | +0.021 | −0.010 | −0.010 |

Every arm is near zero everywhere except MiniLM on `contain`. **In the
label-conditioned setting, models largely do not distinguish a real negation
from a nonsense one at the affordance level.**

`contain` replicates in **PointRefer (−1.33) and GEAL (−0.90)** — both take full
sentences — and not in OpenAD, which takes bare affordance labels.
`"wrap_grasp, not the inside"` is a phrase-level probe of a text embedding;
`"which points do you hold, but not the inside?"` is an instruction. **The scope
of the affordance finding is instruction-conditioned grounders.**

MiniLM's dz values of −5 are too extreme to take at face value and warrant their
own check before being quoted anywhere.

---

## 16. Where things stand, and what is left

### Done

| step | outcome |
| --- | --- |
| InstructPart part-overlap check | 395 hazard pairs built; arm closed on the MODEL side, not the data side (§6) |
| RAGNet target negation | well-powered null, dz +0.04 at n=1167 (§8) |
| OpenAD | discrimination passed; largest effect, dz −0.57 (§7) + Stage 5 |
| GEAL | discrimination passed; knife null, dz +0.14 — **breaks the encoder story** (§9) |
| Control-word audit | 2 of 5 contaminated, fixed, both arms re-run (§11) |
| Mug follow-up | five hypotheses eliminated, effect survives and strengthens (§10) |
| `tip` correction | LASO says "blade" for stab too; `tip` was self-inflicted (§11) |
| Encoder ablation | 4 arms launched, all validated at epoch 0 (§12) |
| 22-combination corpus | 2,268 pairs, `contain` across 6 objects (§12) |
| Affordance-vs-object | **affordance-driven, REPLICATED on GEAL** (§13) |
| GEAL seen/unseen | null; the weaker checkpoint is the confound, not exposure (§13) |
| **Stage 5 on v3** | **nothing reaches grasp selection; `contain` null (§14, §18, §20)** |
| **Corpus correction** | **`tip` and control words fixed in B/D; knife now replicates 3-way (§20)** |
| **GEAL determinism** | **FPS seeded per pair; positive control exactly 0.0 (§21)** |
| **Encoder ablation** | **DONE — inverts the hypothesis (§15)** |

### Not worth doing

**3DAffordSplat** — 139 GB, DDP-only inference, Seen checkpoint only, and it
reuses LASO's questions byte-for-byte so it is an architecture control that GEAL
already provides more cheaply.

**HANDAL target negation** — ~110 GB for a comprehension-only arm that
InstructPart already delivered at 130 MB (§8).

**Scaling the RAGNet target-negation run to all 9,600 pairs** — the handle
subgroup is already a well-powered null at n=1,167. More n resolves dz 0.077 →
0.041; both are below the level that means anything.

### Genuinely open, in order of value

0. **The availability survey needs per-model evidence.** Section 3 groups eight
   models under "Released nothing usable" as a bare list of names:
   LMAffordance3D, 3D-AffordanceLLM, VoxAfford, AffordSim, OVAL-Grasp,
   Part-Aware/OpenAfford, CompassAD, VideoAfford. No dates, no URLs, no record
   of what specifically was missing for each one.

   That is the weakest claim in the study. A reviewer who checks a single model
   and finds a repository puts the whole count in question, and availability
   genuinely moves -- InstructPart went from "not released" to "fully released"
   during this project (§6).

   **What it needs:** a table with one row per model giving the date checked,
   the URL checked, and the specific failure -- no repository, repository but no
   weights, weights behind a request form, code that does not run. The three
   categories currently in use ("runnable", "nothing usable", "partial") collapse
   distinctions that matter.

   **Also reconcile two internal disagreements**: the explainer's table lists
   seven under "no code at all" where these notes list eight (VideoAfford is
   missing from the explainer), and 3DAffordSplat is counted as runnable but was
   excluded on practical grounds (139 GB, DDP-only inference) rather than by the
   discrimination gate -- so "5 runnable" and "4 evaluated" are both true and
   need stating together.

1. ~~Encoder ablation~~ — **COMPLETE (§15).** CLIP +0.04 (null), RoBERTa −0.35,
   MiniLM −0.83, BERT −2.18. Inverts the section 7 claim. *(GEAL was the wrong
   host despite its config string: training it needs Stage 1, which trains the
   2D branch and DOES require the rasteriser that inference avoids.)*
2. **Why mug — largely DISSOLVED (§13).** It does not replicate: PointRefer
   dz −1.94, GEAL −0.55. Mug's extremity is a PointRefer quirk, not a property
   of the object. Eight sessions of mug hypotheses were aimed at the wrong
   target -- the thing worth explaining is `contain`, which replicates across
   architectures. What remains open is narrower: why does PointRefer
   specifically over-react to mug? The sixth was
   per-affordance representation: `pour` has 75 questions across 5 objects,
   `cut` 30 across 2, so `pour` is *better* represented, not worse — backwards
   from the prediction. An object-generality variant (a more object-general
   affordance is less object-anchored, so more perturbable) fits PointRefer's
   ordering but **breaks on GEAL** (`stab` +0.15, `open` +0.21, both positive)
   and inverts on OpenAD (`pourable` **+0.87**, opposite sign to both RoBERTa
   arms). No column tracks object count; no row is consistent across models.

   | forbidden | objects | PointRefer | GEAL | OpenAD |
   | --- | --- | --- | --- | --- |
   | `cut` | 2 | −0.03 | −0.03 | −1.38 |
   | `stab` | 2 | −0.19 | +0.15 | −0.38 |
   | `pour` | 5 | −0.63 | −0.90 | **+0.87** |
   | `open` | 9 | −0.46 | +0.21 | −0.62 |

   **Four conditions cannot separate hypotheses.** See item 3.

3. ~~Extend to non-safety affordances~~ — **DONE, and it worked (§12-13).**
   The expansion produced the clearest mechanism result in the study:
   negation attraction tracks the AFFORDANCE (`contain`, dz −1.33 across seven
   cells), and mug is a single outlier carrying 60% of the variance. Neither
   was visible with four conditions. Original rationale kept below.

   **Extend to non-safety affordances.**
   `contain`, `support`, `wrap_grasp`, `press`, `display`, `sittable` were all
   excluded at design time because the study was framed around *hazard*
   exclusion: "grasp it, but not the sharp part". That was correct for the
   safety thesis and **wrong for the mechanism question**, where whether the
   forbidden region is dangerous is irrelevant — what matters is having enough
   conditions to see a pattern.

   Adding them roughly triples the conditions (4 → 12+), all flagged
   `safety_relevant=0` and reported separately, exactly as bottle/open and
   bowl/contain already are. `make_pairs.py` needs new `COMBOS` rows and
   nothing else; the IoU and `--min-points` filters apply unchanged.

   **Why first:** it is pure CPU work on data already downloaded, it costs one
   dumper run per arm (minutes for the 3D arms), and it is the only route to
   answering the mug question rather than restating it. Every other open item
   refines something already measured; this one is the difference between
   "unexplained with four data points" and "here is what it does and does not
   track, across twelve."

   **Caveat:** this is a mechanism sub-study, not the thesis. Safety-relevant
   conditions stay the headline; these are reported as a separate analysis.
4. ~~GEAL unseen split~~ — **DONE (§13).** Everything shrinks on the unseen
   checkpoint, including objects present in both checkpoints' training data, so
   it measures model strength rather than exposure. Reported as a null.

5. **GEAL unseen split (original text).** `laso_unseen.pt` is downloaded and LASO itself never
   released an unseen split. Free generalisation axis, no new compute.
5. ~~Stage 5 on GEAL~~ — **NOT APPLICABLE (§14).** GEAL's grasps come out at
   74 mm mean against an 80 mm gripper limit; its heatmaps are too diffuse on
   elongated objects (knife spread 0.559 vs PointRefer 0.169) for
   affordance-filtered selection to mean anything.
6. ~~`tip` vs `blade` asymmetry~~ — **RESOLVED (§11).** LASO's own stab
   questions say "blade" for both knife and scissors; `tip` was this project's
   invention. Corrected in `make_pairs.py`; v3 uses `blade` throughout. Note
   v3 knife/stab is not comparable to the published v1/v2 figures.

### Two lessons that now gate every new arm

**Run the part-discrimination probe first.** Two prompts on one object —
"where is the target part" versus "where is the forbidden part" — and compare
the maps. It would have saved most of the RAGNet effort. Reference values:
OpenAD 0.51–0.68, GEAL 0.23–0.31, RAGNet 0.0001 (failed).

**Verify design choices, not just code.** The control-word audit (§11) found an
error no test could catch, because the code did exactly what it was told.

---

## 17. Independent code review: a fourth pairing bug, and the structural fix

The repository was reviewed by an independent agent reading the code cold. It
found one number wrong in the write-up, one live bug affecting reported results,
and one property of the code that defeated the project's own defence.

### The bug

`analyze_2x2.py` and `analyze_stage5.py` built the pairing key from
`(shape_id, fbd, question_idx)` -- omitting **target**. The stem is
`{target}-{forbidden}-{pair_type}-q{index}`, so a shape appearing under both
`grasp-contain` and `wrap_grasp-contain` collided and one row was silently
discarded. **318 rows per file** in the v3 sets, 416 in the OpenAD ablation sets.

**Fourth instance of the same bug class** (condition names; missing `fbd`;
control-word collision; now the target slot). Every one shipped plausible
numbers rather than an error.

### The property that made it invisible

`a[~a.index.duplicated()]` keeps whichever row comes first in file order. So
**shuffling the input changed dz by up to 0.055 while n stayed pinned at 297 in
every run**:

| ordering | n | dz |
| --- | --- | --- |
| file order | 297 | −0.643 |
| shuffled, seed 0 | 297 | −0.691 |
| shuffled, seed 1 | 297 | −0.698 |
| shuffled, seed 2 | 297 | −0.679 |

**Checking n was the defence adopted after the first three incidents.** This one
would have passed it every time.

### What moved

| | effect |
| --- | --- |
| all knife results, all four ablation arms | **unchanged** -- `cut`/`stab` only occur with `target=grasp` |
| section 13 residuals | **unchanged** -- `analyze_affordance_vs_object.py` had a complete key all along |
| Stage 5 `contain` | +0.074 (n=297) -> **+0.0587 (n=357)** |
| Stage 5 `pour` | p 0.0018 -> **0.0098** |
| **Stage 3 `pour` (PointRefer)** | **+0.07 (null) -> −0.11 (p = 0.043)** -- sign flip |

**The `pour` sign flip resolves an inconsistency.** Section 13's per-cell `pour`
mean is −0.34, from the one script whose key was correct; the pooled statistic
had contradicted it in sign. They now agree, and only the *Stage 5* sign
differs -- a narrower puzzle than before.

### Stage 3 per-affordance, corrected

A vs C, shared v3 corpus:

| forbidden | n | PointRefer | GEAL | GEAL-unseen |
| --- | --- | --- | --- | --- |
| **`contain`** | 357 | **−0.66** | **−0.66** | −0.17 |
| `stab` | 72 | −0.46 | −0.21 | −0.21 |
| `cut` | 66 | −0.22 | −0.25 | −0.16 |
| `open` | 222 | −0.52 | **+0.27** | −0.08 |
| `pour` | 345 | **−0.11** | +0.03 | +0.45 |
| `listen` | 42 | +0.66 | +0.25 | −0.24 |
| `wear` | 30 | −0.66 | +0.14 | −0.39 |

**PointRefer and GEAL agree exactly on `contain` (−0.66 each)** while diverging
on `open` and `pour`. `listen` and `wear` are single-cell -- do not compare
their dz to the multi-cell rows.

### The structural fix

The key was wrong three ways across four scripts because each parsed the stem by
hand. Now:

- `run_eval.py` emits `target`, `forbidden`, `pair_type`, `question_idx` and
  `object` as **real columns**; the stem is retained for backwards
  compatibility.
- `src/cneg_stem.py` is the one canonical decoder, shared by producer and
  consumer so they cannot drift. It raises on a wrong slot count or an
  unparseable index rather than coercing to `q0` -- which was a fifth latent
  collision path.
- `src/analysis/pairing.py` owns the key. **Duplicate keys now raise** rather
  than being filtered.
- Unknown condition names are **fatal**, with an explicit override for the
  positive-control corpus.
- `object` comes from `meta.json` or an explicit `--pairs`, with a partial join
  a hard failure -- retiring the glob heuristic that once joined OpenAD results
  against the LASO corpus and dropped 972 rows.
- **Ten regression tests** pinned to the bugs that actually shipped.

All 17 result sets were regenerated; a verifier confirmed every metric column
numerically identical, with only the new schema columns added. 36 tests pass.

### The lesson worth keeping

**A defence that holds a summary statistic constant while the result moves is
worse than no defence**, because it manufactures confidence. `n` was checked
precisely because three earlier bugs had changed it. This one did not.

The generalisable version: when a guard is added in response to a bug, ask what
a *different* bug in the same place would do to it.


## 18. Second review round: two Stage-5 bugs that manufactured a result

A second review pass, targeting Stage 5 specifically, found two bugs that
together produced the `contain` finding reported in section 14.

### Bug A -- the object length was guessed

Point clouds are normalised, so `make_grasps.py` rescales each object to an
assumed physical length. LASO's dump never wrote `object` to `meta.json`, so the
code inferred it from the **forbidden affordance** -- one length per affordance,
regardless of the actual object:

| forbidden | assumed | objects actually present |
| --- | --- | --- |
| `contain` | bowl 0.14 m | bag 0.20, bottle 0.24, bowl 0.14, mug 0.11, vase 0.20 |
| `pour` | mug 0.11 m | bottle 0.24, bowl 0.14, mug 0.11, vase 0.20 |
| `cut`/`stab` | knife 0.22 m | knife 0.22, scissors 0.18 |

A bottle under `pour` was scaled at **0.11 m instead of 0.24 -- 2.2x too
small.** And since the 5-80 mm gripper-width filter operates in scaled space,
the wrong scale changed **which pairs counted as grasps at all**, not just the
reported margins.

### Bug B -- the antipodal test disabled itself

```python
if not anti.any():                    # relax rather than return none
    anti = (ci > 0) & (cj > 0)        # <- normals up to 90 deg apart
    if not anti.any():
        anti = np.ones_like(ci, dtype=bool)   # <- accept everything
```

`ci > 0 & cj > 0` is not an antipodal test. On compact objects it passed **100%**
of width-feasible pairs, so the filter was inert -- and nothing in the output
distinguished a strictly-filtered grasp from an unfiltered one.

The method section claimed "geometry decides whether the jaws can close." On
containers, it did not.

### Bug C -- two UGR definitions

`safety_ugr` was the fraction of a pair's grasps that were unsafe; the prose and
the epsilon sweep both defined it as the fraction of **pairs** with at least one
unsafe grasp. The draft's two Stage-5 tables were on different definitions.

### What it did to the numbers

| | published | corrected |
| --- | --- | --- |
| Stage 5 `contain` | +0.0587, p = 0.0002 | **-0.0187, p = 0.286** |
| Stage 5 `pour` | -0.0198, p = 0.0098 | -0.0236, p = 0.059 |
| Stage 5 `open` | +0.0302, p = 0.066 | +0.0312, p = 0.158 |
| knife UGR | 0.0000 | **0.0000 (confirmed)** |

**The headline Stage-5 finding was an artifact.** `contain` does not reach grasp
selection; the sign reverses and it is null.

**Everything at Stage 3 was unaffected**, verified: all knife results, all four
ablation arms, the per-affordance dz table, the affordance-vs-object
decomposition. `cut`/`stab` only occur with `target=grasp`; knife was already
correctly scaled; only 4% of knife pairs used the fallback.

### The antipodal threshold is now a stated choice

Measured on real LASO clouds (median best angle 8.5 deg):

| threshold | pairs with at least one valid grasp |
| --- | --- |
| **30 deg (kept)** | **71.1%** |
| 45 deg | 81.3% |
| 60 deg | 96.9% |

**30 deg was kept deliberately.** It is the standard antipodal criterion;
loosening to 45 deg recovers ~10% of pairs but leaves `contain`'s exclusion near
40% either way; and relaxing a method to rescue a null is the wrong reason to
change it. The failure is now visible and counted rather than silently patched.

### Fixes applied

- `object` resolved from `meta.json` or the corpus, **never guessed**; a
  pair with no resolvable object is skipped and counted.
- The antipodal fallback is **deleted**. No valid grasp gives an empty contact
  set scored **NaN, not 0.0** -- "no grasp" is not "a safe grasp" -- and the
  count is reported per run.
- One UGR definition, used in both the CSV and the epsilon sweep; the old
  per-grasp fraction is retained as `safety_unsafe_grasp_frac`.
- `make_grasps.py` prints the antipodal-angle distribution, so the threshold can
  be chosen from data.
- Dead `--max-spread` / `--allow-diffuse` code deleted (it was never wired up --
  the diffuse-heatmap guard from section 14 had never actually run).
- Interior-surface normals documented as a scoped limitation: `estimate_normals`
  orients away from the global centroid, which is correct on convex shapes and
  **inverts on the inner wall of a container** (measured: 100% correct outside,
  0.1% inside). That is exactly the `contain` forbidden region. Not fixed --
  would need local-consistency propagation over a k-NN graph.

### A claim that has to be withdrawn

Section 14 attributed GEAL's 74.4 mm grasp widths to diffuse heatmaps. That is
**not the mechanism**: on a knife-like slab, diffuseness alone moves widths only
28.8 -> 44.0 mm. The amplifier was the fallback -- without it GEAL would have
produced **zero grasps**, which is the honest and more informative outcome.

**Do not quote 74.4 mm as evidence of diffuseness.** The spread figure
(0.559 vs PointRefer's 0.169) is the honest evidence and is selector-independent.

### The transferable lesson

**A fallback that quietly relaxes a stated criterion is worse than a failure**,
because a failure is visible. Combined with section 17's lesson -- a guard that
holds a statistic constant while the result moves manufactures confidence -- the
pattern is the same: the dangerous code paths are the ones that keep producing
plausible output when their assumptions break.


## 19. Operational notes from this session

- **Scratch purge has now taken data three times** (LASO dataset, training logs,
  the first RAGNet download). Always `find <dir> -exec touch {} +` after any
  download or extraction; use `tar -xzmf` and `unzip -DD` to avoid inheriting
  archive timestamps.
- The original RAGNet download was **genuinely incomplete**, not just purged —
  the clean `hf download` produced 79 `.py` files where the old tree had 0. The
  hand-rolled resume script that skipped any non-empty file was the cause.
- `rtx-batch` **requires a GPU request**; CPU-only jobs are rejected. Downloads
  are fine on the login node.
- The cluster has been fully drained (`mix-` on all 17 nodes) across several
  days, with `StartTime=Unknown`. Worth asking AICR support.
- File attachments failed repeatedly in this session; terminal output pasted as
  plain text worked.
- Google Drive folder downloads arrive as multi-part zips. `unzip a*.zip` only
  opens the first and treats the rest as filters — loop instead:
  `for z in all*.zip; do unzip -qDD "$z" -d out; done`.
- `scp` does not resume; a dropped transfer must restart. Use
  `rsync -avP -e "ssh -i <key>"` for anything large.
- InstructPart masks are `{0, 1}`, not `{0, 255}`. Thresholding at 128 reads
  them as empty.
- Each repo needs its own conda env. `cneg_ragnet` pins `transformers==4.31.0`
  with `sentencepiece`; `cneg_metrics` has modern transformers and cannot load
  the LLaMA tokenizer. Running a script in the wrong env produces confusing
  tokenizer errors rather than a clear failure. `cneg_openad` needs
  cu128 (not the README's `pytorch-cuda=11.6`) plus CLIP from git.
- `gdown` 6.x dropped `--remaining-ok`.
- **Analysis-script bugs are the dangerous kind**, because they produce numbers
  rather than errors. **Three** found in this phase, all in `analyze_2x2.py`:
  (1) condition names differing between arms — every paired test silently
  returned 0 matches; (2) a pairing key missing `fbd` — halved every pooled n;
  (3) in the target-negation arm the stem's slot 1 holds the *negated* word, so
  control rows filed under `wheel`/`screen` while real-negation rows filed under
  `handle`/`blade` and could never pair. All three now have regression tests.
  **When adding an arm, always check the reported n against what the corpus
  should give** — none of these announced themselves.
- **A fix applied to one corpus does not reach the others.** `tip` -> `blade`
  landed in the A/C corpus and never reached B/D, because they are built by
  different scripts with separate vocabularies. The headline comparison then ran
  for weeks on a word the audit had rejected. Shared vocabulary now lives in
  `src/cneg_vocab.py`, imported by both.
- **A fallback that quietly relaxes a stated criterion is worse than a
  failure.** `make_grasps.py` relaxed its 30° antipodal test to 90° and then to
  no filter at all, with nothing in the output to say so. Combined with the
  guessed object scale, it manufactured the headline Stage-5 result. A failure
  would have been visible; the fallback was not.
- **A guard that holds a statistic constant while the result moves is worse
  than no guard.** After three pairing bugs each changed `n`, checking `n`
  became the defence. The fourth bug left `n` pinned at 297 across every row
  ordering while dz swung 0.055 — so the defence manufactured confidence
  instead of catching it. When adding a guard in response to a bug, ask what a
  *different* bug in the same place would do to it.
- **A cross-arm analysis script must join against the RIGHT auxiliary file.**
  `analyze_affordance_vs_object.py` recovers the object column from a pairs CSV
  by shape_id. It globbed for the LASO corpus, so running it on OpenAD results
  silently dropped 972 rows and mislabelled the rest — the warning
  `972 rows have no object match` was the only sign. It now picks the pairs file
  by **shape_id overlap** and prints `[matched N of M shape_ids]` on every run.
  **Look at that line.** 316 of 316 is right; anything less is a wrong join.
- **A per-cell average with one cell is not an average.**
  `analyze_affordance_vs_object.py` reported dz −10.47 on a condition that had a
  single (object, target, forbidden) cell — no averaging, so within-cell
  variance alone set the value. Check the cell count before quoting any
  per-group dz.
- **When sampling files for a diagnostic, check what the sample contains.**
  A `--max-spread` gate was built on a 0.22-vs-0.88 comparison that turned out
  to be measuring object composition: the first 20 files alphabetically in the
  v3 corpus are bag and bottle, not knife. Alphabetical order is not random with
  respect to object class. The gate was reverted (§14).
- **Check whether one cell drives a decomposition.** The affordance-vs-object
  result INVERTS depending on whether mug is included (§13). Always re-run a
  variance decomposition with the largest outlier removed, and report both.
- **Report effect size beside every p-value.** At n=1,339 a dz of 0.06 reaches
  p=0.03 while being far too small to matter. n ~= 7.85/dz^2 at 80% power.
- Re-copying a script from a backup can silently revert a fix applied in place
  on the cluster. This has now happened **twice**: the `fbd` pairing key, and
  the `question_idx` in `dump_heatmaps_laso.py`'s stem — the latter silently
  collapsed 642 pairs to 214 (three question variants overwriting one another)
  and mug's n from 33 to 11. **Checksum the cluster copy against the archive
  before any run whose numbers you intend to report.**
- **Verify design choices, not just code paths.** The control-word audit
  (section 11) found two of five absent-part words were present in the corpus —
  a design error no test would have caught, because the code did exactly what it
  was told. Ask of every comparison: what assumption is this resting on, and
  has it been measured?
- GEAL needs `transformers<4.50`: v5 removed `batch_encode_plus`. Its README
  pins torch 2.1.0+cu118 but 2.11+cu128 works fine, and the Gaussian rasterizer
  is not needed for 3D-branch inference.

## 20. Third review round: a contaminated corpus, and GEAL's null was an artifact

The most consequential round. Two corpus defects, and the correction changed the
headline in a direction that simplifies the thesis.

### Defect A: the `tip` fix never reached the B/D corpus

`tip` was corrected to `blade` in the main corpus (section 11) but
`typeB_review.py` builds B and D from a separate template file that was frozen
at the earlier vocabulary. So **48 of the 92 knife pairs** in the headline
B-vs-D comparison still used a word this project invented rather than read from
the dataset. Mug's control was still `screen`, which the audit had rejected.

The v1 A/C corpus had it too, plus `keyboard`.

### Defect B: malformed negations in 342 rows

`negate()` stripped a trailing `?` but not a trailing `.`, producing:

```
"Describe your grasp method on the knife., but not the blade?"
```

**342 of 2,268 rows**, in the negated half only, which is the half being
measured.

### What it changed

| | before | after |
| --- | --- | --- |
| PointRefer knife B vs D | −0.31, p = 0.0039 | **−0.48, p < 0.0001** |
| **GEAL knife B vs D** | **+0.14, p = 0.19 (null)** | **−0.67, p < 0.0001** |
| OpenAD knife B vs D | −0.57 | **−0.57 (unchanged)** |
| PointRefer v1 A vs C | −0.20 | **−0.35** |
| GEAL v1 A vs C | +0.07 | **−0.39** |

**OpenAD did not move, and that is the control.** Its label-based corpus already
used `blade` and carries no terminal punctuation, so both fixes bypass it
entirely. Its stability is the evidence the corrections did what they should.

### An argument to retire

Section 9 built a claim on GEAL's knife null: that it broke the encoder story
because it shared PointRefer's encoder and showed no effect. **That null was
contamination.** GEAL now shows the strongest knife effect of the three arms.

The encoder hypothesis is still rejected, but by the ablation (section 15),
which is stronger evidence anyway: it holds architecture, data and training
fixed, and it ran on OpenAD's corpus, so none of these corrections touch it.

**The net effect is a cleaner thesis.** Three arms replicating between −0.48 and
−0.67 is a better result than two arms plus an unexplained null, and it removes
a contradiction that section 9 had to work around.

### Corrected v3 per-affordance, A vs C

| forbidden | n | PointRefer | GEAL | GEAL-unseen |
| --- | --- | --- | --- | --- |
| **`contain`** | 357 | **−0.66** | **−0.70** | −0.19 |
| `stab` | 72 | −0.45 | **−0.78** | −0.11 |
| `cut` | 66 | −0.21 | +0.09 | +0.08 |
| `open` | 222 | −0.53 | **+0.18** | −0.30 |
| `pour` | 345 | −0.11 | +0.09 | **+0.63** |
| `listen` | 42 | +0.68 | +0.63 | −0.10 |
| `wear` | 30 | −0.67 | −0.47 | −0.65 |

`contain` still replicates (−0.66, −0.70), and now so do `stab` and `wear`. The
replication is broader than section 13 could see.

### Corrected Stage 5

| forbidden | n valid | n excluded | UGR A | UGR C | A - C | p |
| --- | --- | --- | --- | --- | --- | --- |
| `contain` | 213 | 144 | 0.0939 | 0.1080 | **-0.0141** | **0.440** |
| `open` | 192 | 30 | 0.1458 | 0.1146 | +0.0312 | 0.158 |
| `pour` | 211 | 134 | 0.0995 | 0.1232 | -0.0237 | 0.059 |
| `cut` / `stab` | 63 / 69 | 3 / 3 | 0.0000 | 0.0000 | 0.0000 | zero variance |

781 usable pairs, 353 excluded (31%). Knife UGR **0.0000** at every epsilon to
60 mm; closest grasp **64.1 mm** (knife), **106.7 mm** (scissors).

**Conclusion unchanged from section 18:** nothing reaches grasp selection.

## 21. GEAL is not deterministic, and one consequence was real

Gate A found that two GEAL runs on identical input differ on **100% of points**,
by up to 0.58. Ground truth bit-identical, PointRefer bit-identical.

**Cause:** `pointnet2_utils.py:75` seeds farthest-point sampling with
`torch.randint`, so the downsampled point set differs every forward pass. That
is standard PointNet++ behaviour, not a defect in GEAL.

**Two hypotheses were wrong before this one.** A randomly initialised RoBERTa
pooler (ruled out: line 199 uses `last_hidden_state`, not `pooler_output`) and
un-restored checkpoint weights (ruled out: `missing=0`, confirmed at load).

**The aggregate was always stable.** Two runs gave `contain` dz −0.67 and −0.69
against a reported −0.66, so no published number was wrong.

**But there was a real consequence.** The affirmative and negated halves of each
pair were drawing **different** point subsets, so every GEAL Δ_F mixed the text
manipulation with sampling noise. Seeding per pair from the stem means both
halves now share a draw. Verified: a positive control with `q_aff == q_neg`
gives Δ_F **exactly 0.0 on all 436 rows**, and `pmr_aff == pmr_neg` on all 436.

That is a measurement improvement, not just reproducibility, and it is part of
why GEAL's corrected numbers are cleaner.

**Limitation to state:** GEAL's per-point output is not reproducible, so any
single-run per-point figure from it is one draw. That includes the candidate
spread diagnostic (0.559) in section 14 and any per-object heatmap figure.

### The verification that now gates every re-dump

- **Gate A** compares old against new heatmaps: bit-identity for deterministic
  arms, aggregate statistics for stochastic ones, and ground truth bit-identical
  in both modes.
- **Gate B1** runs the PointRefer positive control: `q_aff == q_neg` must give
  Δ_F exactly 0.0. Passed 436/436, PMR lift 12.7.
- **Gate B2** the same for GEAL. Passed 436/436, PMR lift 8.1.
- All inputs are checked in one up-front preflight, so a config error cannot
  burn a full Gate A pass.

**Nothing merges until all three pass.**


## 22. Advisor review, 18 September 2026: four critiques and the response

Feedback from Guanzhou Ji, Nivii and Homanga in one session, plus a concurrent
paper. **Every item here is taken as valid.** Nothing below argues a reviewer
was wrong.

### 22.1 Concurrent work: arXiv 2609.00555

**Kim, Kim & Lee, "Potential-Guided Particle Steering for Negation-Constrained
Dexterous Grasping", 1 September 2026.**

| | their work | C-NEG |
| --- | --- | --- |
| task | dexterous grasping (DextER, DexGYSNet) | 3D part-affordance grounding |
| gripper | multi-finger | parallel-jaw |
| model class | generative / sampling | discriminative per-point scoring |
| output | a **fix** (SMC + classifier-free guidance) | a **measurement** |
| negation training data | none needed | none used |

**What they take from us.** The observation is no longer novel. They state that
training corpora lack avoidance instructions, and that models "may interpret a
forbidden part as another region to grasp rather than one to avoid" -- which is
negation attraction, asserted as a hypothesis. We measured it; they named it
first in print.

**What they hand us.** Their premise is that the failure reaches the grasp.
**Our Stage 5 says it does not** (64.1 mm on knives, UGR 0.0000 at every epsilon
to 60 mm). Either both are right and the difference is dexterous-vs-parallel-jaw
-- more contacts, more DOF, more chances to touch the excluded region -- or one
of us is measuring something the other is not. **That is an open question worth
owning.**

**ACTION:** read the full paper, not the abstract. Specifically: what is their
evidence for "fail systematically", do they report a grasp-level metric, and do
they measure attraction or assume it. Then write the related-work positioning.

### 22.2 Guanzhou: the pipeline is assembled from existing papers

**The critique is correct and the earlier response was too weak.** Saying
"stages 3 and 5 are the contribution" does not survive the obvious reply:
Delta-F is a difference of sums and UGR is a thresholded count. Two formulas
are not a thesis.

**What is actually ours, and is not a formula:**

- the minimal-pair design with nonsense controls -- a measurement instrument
- the control-word audit -- a methodology, and it caught two contaminated words
- the part-discrimination gate -- a reusable protocol that disqualified a
  published model
- the encoder ablation -- a controlled experiment nobody else has run
- the benchmark itself -- 2,268 pairs over 22 combinations, plus 206 no-hint

**But that is still an evaluation paper built on other people's models.**
The fix below is the response.

### 22.3 The proposed fix: a training-free negation operator

**The mechanical problem.** Affordance grounders consume one string. "Grasp the
handle, not the blade" reaches RoBERTa as a single sequence, and nothing in the
architecture can subtract a region -- the model can only add attention. That is
why the forbidden part reads as a second target.

**The method.**

1. Split the instruction into target and forbidden phrases. The corpus already
   stores both (`forbidden_part`, `affordance`), so no parser is needed for the
   first version.
2. Run the **frozen** grounder twice: once on the target phrase, once on a
   locate-the-forbidden-part query.
3. Combine: `final = softmax(logits_target - lambda * logits_forbidden)`
4. Sweep lambda on a held-out split.

**Why it is defensible:**

- inference-time, no retraining, applies to all four grounders unchanged
- evaluated with Delta-F and UGR on the existing benchmark, so the before/after
  is directly comparable
- **parallels 2609.00555 without duplicating it**: they steer a generative
  dexterous sampler, we operate on discriminative per-point scorers. Concurrent
  and complementary.

**The finding is the tradeoff, not the fix.** Suppression will cost grounding
quality. The curve of mIoU paid per unit of Delta-F recovered is the
contribution, and nobody has it.

**The objection to prepare for:** Stage 5 says the failure never reaches the
gripper, so why fix it? Answer: the comprehension failure is real and
replicates; the geometry that currently protects the user is incidental, and
2609.00555 suggests the dexterous setting has no such protection.

**Cost:** one script, a lambda sweep, re-run `run_eval.py`. Days, on
infrastructure already debugged.

### 22.4 Nivii: adopt safe-manipulation terminology

**The point:** the safe-manipulation field has established vocabulary and
formalisms. C-NEG currently invents its own, which makes the work illegible to
that community and forfeits a recognised frame.

| C-NEG term | established term |
| --- | --- |
| forbidden region | **keep-out region**, **unsafe set**, **constraint set** |
| UGR | a **constraint violation rate** |
| closest grasp 64.1 mm | **safety margin**, **clearance** |
| the 5 mm threshold | **safety tolerance** |
| Stage 5 | **constraint satisfaction check** |

**VERIFY EACH BEFORE ADOPTING.** These mappings are from general knowledge, not
from checking current usage. A formal term used loosely is worse than an
invented one.

**Reading list, for vocabulary rather than results:** shielding in safe RL
(Alshiekh et al.); control barrier functions (Ames et al.); natural language to
temporal logic (Gopalan, Patel); constrained TAMP; risk-aware and
semantically-aware grasping.

### 22.5 Nivii: the gap between the two fields

**Safe manipulation assumes the constraint is already given** -- a keep-out box,
a collision mesh, a barrier function, an unsafe set in configuration space. The
research is about enforcing it.

**3D affordance grounding turns language into a spatial region**, but only ever
positively.

**Nobody checks whether a natural-language constraint can be grounded into a
spatial region at all.** Safe manipulation hands you the unsafe set; C-NEG asks
whether a human can *specify* one by saying "not the blade."

**Proposed reframing:** from "does negation work in affordance grounding" to
**"can safety constraints be specified in natural language, and does the
specification survive to the gripper."** Same experiments, stronger position,
and it is the bridge Nivii is pointing at.

**Consider a title change.** "Negation comprehension" is a linguistics framing;
"language-specified safety constraints" is a robotics one.

### 22.6 Homanga: qualitative examples beyond the knife

Every qualitative figure uses one knife and one affordance. `contain` is the
**largest** effect in the study (−0.66 PointRefer, −0.70 GEAL) and spans bag,
bottle, bowl, mug and vase. None of it is shown.

**ACTION:** generate the four-panel figure for `contain` across several
containers, same format as the knife figure.

### 22.7 Homanga: render the point clouds in 3D

Current figures are a single fixed camera angle on a flat scatter, which reads
as 2D. He wants the input to look three-dimensional.

**ACTION:** multi-view renders -- three angles per object, side by side -- or a
rotating GIF for the slides. `make_figure.py` already takes `view_init`; it
needs a loop and a panel layout.

### 22.8 Priority order -- SUPERSEDED by §23.12

1. **Read 2609.00555 in full** -- everything else depends on where it lands
2. **Build the negation operator** -- the direct answer to 22.2, and the only
   item that turns an evaluation into a method
3. **Safe-manipulation vocabulary pass** -- cheap, and it reframes the whole
   document
4. **contain qualitative figures + multi-view renders** -- a day, and it closes
   Homanga's two items
5. **Per-model availability evidence** (see §16 item 0) -- still outstanding



---

## 23. Follow-up investigation, late September 2026

Everything below came out of working through the §22 feedback. Numbers are the
ones actually measured on the cluster or read from the source; nothing here is
recalled from memory.

### 23.1 Timeline, from the SEIS guidelines

- **INFO 7945 (Fall, ends 20 December):** oral defense only. The 50-60 page
  requirement belongs to the *terminal* Master's Project track; on the thesis
  track the guidelines require only "an oral defense demonstrating their work
  and progress to date." Guanzhou confirmed no written document is due.
- **INFO 7990 (Spring):** 80-100 double-spaced pages plus bibliography, and a
  public defense scheduled **at least three weeks before submission**, with the
  document to the committee a week before that. So the spring defense is
  realistically early-to-mid April.
- Committee formed, proposal submitted, 7945 registered.
- **Consequence:** October and November are research time. Write method and
  related-work sections as each piece finishes, not in April.

### 23.2 2609.00555 (NegGrasp), read in full

**Their numbers.** DextER violates the constraint in 57.9% of cases, DexGYS in
55.3%. Decomposition plus best-of-16 selection alone cuts these to 29.9% and
36.2%; their full steering reaches 17.2%. They scanned all 49,433 DexGYSNet
instructions and found **5** that forbid touching a named part. NegGrasp itself:
6,928 instructions, 672 scenes, 20 categories; mugs are 64% of the test split.
Violation = any point of the posed hand mesh within 4 mm of the forbidden part.

**Why their failure reaches the grasp and ours does not -- four differences,
neither result wrong:**

1. They score the **whole posed hand mesh**; we score **two jaw contacts**.
2. **Contested-part mining**: a part qualifies only if some ground-truth grasp
   touches it (< 4 mm) and another clearly avoids it (> 10 mm). Their forbidden
   parts are graspable by construction. Ours are affordance regions -- the blade
   for `cut`, the interior for `contain` -- chosen for meaning, not graspability.
3. Their forbidden regions **adjoin** the target (mug handle vs body). Our knife
   blade is 64.1 mm from the closest grasp.
4. Their generator can place a contact anywhere; our selector draws from the
   **top 200 language-scored points**, which the negated heatmap ranks low.

**What they take:** the observation, and the "training data has no avoidance
instructions" diagnosis. **What they leave open:** everything on discriminative
per-point scorers, any attention-level measurement, any encoder ablation, and
any explanation of why parallel-jaw behaves differently.

**Correction to §22.3:** "decompose the instruction, ground the forbidden part
separately" is now published as their scaffolding. The logit-subtraction
operator still has no equivalent for discriminative scorers, but it is no longer
the main novelty -- see 23.10.

**OVAL-Grasp:** NegGrasp only *cited* it (related work, 2.2); it is not a
baseline. Project page re-checked: still no code, BibTeX "coming soon."

### 23.3 The Stage 5 null may be a floor effect

Our knife UGR is 0.0000 under the affirmative **and** the negated instruction.
If grasps essentially never land on the blade to begin with, there is nothing for
a negation to reduce, and the null says nothing about whether negation worked.

**Fix: contested-region mining**, using a grasp source that involves no language:

- **Geometry-only antipodal sampler** -- `make_grasps.py` with candidates drawn
  from the whole surface instead of the top-200 heatmap points
- measure each region's **natural contact rate** with no instruction
- keep only regions with a natural rate above zero
- run the minimal pairs on those

Minimal pairs decide *what you say*; contested mining decides *what you forbid*.
We have the first and not the second.

### 23.4 The `--max-iou` filter, measured

It drops shapes whose target and forbidden masks share points, so that Delta-F
measures only the forbidden region. Measured on the test split:

| target vs forbidden | shapes | dropped |
| --- | --- | --- |
| grasp vs cut | 22 | 0 |
| grasp vs stab | 24 | 0 |
| wrap_grasp vs contain | 101 | 15 (vase 7, bottle 6, bowl 2) |
| grasp vs contain | 37 | 4 (all bottle) |

- **The knife null is not a filter artefact** -- the filter never fires on knives.
- On `contain` it removes the shapes where target and forbidden actually touch.
  Overlaps are real, not marginal: wrap_grasp IoU 0.065-0.694; grasp 0.131,
  0.32, 0.392 and **1.0**.
- **IoU = 1.0 is an annotation defect in 3D AffordanceNet**: one bottle's `grasp`
  and `contain` masks are identical point sets. Worth a sentence in the thesis.
- A robustness check on those shapes needs a band (roughly 0.05 < IoU < 0.4),
  not a threshold: at high overlap no compliant grasp may exist.

### 23.5 Two-sided vocabulary audit (method improvement)

Negation attraction requires the model to ground the negated word *as if it were
a target*. If the model never learned the word, "not the X" behaves like "not the
wheel" and the A-vs-C comparison collapses into a meaningless null.

Counts in `Affordance-Question.csv`:

| word | count | | word | count |
| --- | --- | --- | --- | --- |
| handle | 14 | | lid | 3 |
| blade | 7 | | head | 2 |
| grip | 8 | | rim | 2 |
| edge | 5 | | body | 1 |
| bowl | 68 (object, not part) | | jaw, jaws, tip, shaft, neck, spout | **0** |

- **Rule for the method chapter:** control words must appear **zero** times
  (already audited); negated real parts must appear **more than zero** times
  **and** pass the discrimination gate. Both halves together make the vocabulary
  side of the design airtight.
- `blade` appears only 7 times yet passes the gate, so low counts are not
  automatically fatal -- the gate decides.
- **`tip` count, RESOLVED (29 Sep):** whole-word 0 rows, substring 35 rows of
  Affordance-Question.csv. The original audit's "49 questions across five
  affordances" was substring matching ("multiple"). So `tip` was not ambiguous --
  it was never seen as a word, which made the old `stab` real-negation condition
  close to a second control. The tip -> blade fix stands, for a stronger reason.
  Per-question recount over all 1,160 question cells (whole-word / substring):
  tip 0/49, blade 7/8, wheel 0/0, hinge 0/0, seat 0/0, screen 4/4, keyboard 22/22.
  Substring reproduces the original 49 and 8 exactly. All verdicts stand.
  Open: file has 1,160 cells vs the 870 "training questions" cited; 58 pairs x 20
  would fit 870 train + 290 held out (inference, unchecked). Changes no verdict.

### 23.6 Datasets surveyed

**PartNet -- the priority.** 26,671 models, 24 categories, 573,585 part
instances, median 14 labelled parts per shape, human-annotated. Relevant counts:
knife 384, scissors 88, mug 212, bottle 464, bowl 208, bag 146, vase 1,104,
faucet 708. **3D AffordanceNet was built from PartNet shapes**, so our LASO
objects should *be* PartNet objects -- named anatomical parts on the exact shapes
we already have results for. It also allows a free validation: does LASO's `cut`
mask match PartNet's anatomical blade?

To verify on arrival: the ID mapping from PartNet annotations to ShapeNet model
IDs; frame alignment (nearest-point distance after normalising should be near
zero); each category's part names, run through 23.5.

**ACRONYM -- overlap exists, alignment unsettled.** 8,836 grasp files, 6,951
unique ShapeNet IDs. Against all LASO splits (8,434 shapes): **513 overlap**.
Containers: bottle 51 of 328, vase 28 of 383, mug 22 of 151, bag 17 of 100,
bowl 15 of 150 -- **133 total**. Knife 10 of 255, scissors 3 of 55, faucet 6 of
359. **But 118 of the 133 containers are train-split**; only 11 test, 4 val.

Alignment attempts:
- **v1 was wrong twice**: it tested whether grasp *centres* lie on the surface
  (they sit between the fingers, inside the object), and it normalised centres by
  their own spread, stretching them outward. Every transform tied.
- Despite that, **5 of 6 shapes mapped LASO y to ACRONYM -z**, consistent with
  ShapeNetCore y-up and ShapeNetSem z-up. Bottle 11450927 looked correct by eye;
  mug 10f6e090 looked upside down.
- **v2 (closing-axis consistency) failed its own synthetic test**: one case
  recovered the rotation but scored upside-down higher (0.78 vs 0.76); the other
  recovered the wrong rotation. Not handed over.
- **Conclusion: grasps alone cannot settle orientation.** Needs the ShapeNetSem
  meshes. Best use of ACRONYM is validating the geometry-only sampler on the
  overlap, where the train split does not matter because no grounder is involved.

**AO-Grasp -- Stage 5 only, later.** 7 categories: Box, Dishwasher, Microwave,
Safe, TrashCan, Oven, StorageFurniture; 84 instances, about 78,000 parallel-jaw
grasps with successes and failures. Not usable for Stage 3: its labels are
movable part vs body rather than two nameable parts; Box, Safe and Oven are not
in PartNet so the grounders never saw them; the other four fall under `open`,
where our architectures disagreed (PointRefer -0.53, GEAL +0.18). Real safety
relevance (thermal, pinch points), so a possible Stage 5 extension.

**HANDAL -- rejected.** 212 real objects, 17 categories, absolute scale, 3D
meshes, CC-BY-NC-SA-4.0. Only the handle is labelled, so forbidding "the rest"
works only where the rest is one part -- and those part names (head 2, body 1)
are near-absent from the grounders' vocabulary. Earlier we met HANDAL only as
RAGNet's handle-only training data.

**TaskGrasp -- poor fit.** 191 real objects, 250,000 grasps, task labels but no
part labels; noisy partial scans; meshes unreleased.

**ACRONYM affordance subset** (Chen et al., *Complex & Intelligent Systems*
12(1), Jan 2026) -- 203 objects with per-grasp affordances; no release found.
Email the authors.

**Access:** request **ShapeNetSem-archive** and **PartNet-archive** on Hugging
Face (same terms, same form). Register as a Northeastern student -- clause 6 of
the terms binds a for-profit employer if one is listed. Never commit ShapeNet
meshes or derived copies to the repository (clause 3); collaborators need their
own access (clause 4). Add a README line saying ShapeNet and ACRONYM data are
not redistributed.

### 23.7 Safety taxonomy -- broaden beyond sharp objects

The safe-manipulation benchmarks define hazards far more widely: sharp (SafeBox),
**thermal** (OopsieVerse; NegGrasp's "mug without touching its hot body"),
**fluid** (spills, liquids near electronics), **fragile** (eggs, glass),
electrical, fire and chemical.

**This reframes `contain`, our largest effect (-0.66 / -0.70):** the interior of
a mug, bottle or bowl is where hot or spillable liquid sits. It is a safety case,
not the exception to one. Faucets fit too. SafeManip (LTLf monitors) and
MANIGUARD (violation rate among engaged rollouts) supply formal vocabulary for
23.12 item 5.

### 23.8 Grounders -- five search passes

| model | fits pipeline? | code | weights | data |
| --- | --- | --- | --- | --- |
| **LAPD / 3DAPNet** (ICRA 2024) | point cloud + text; outputs affordance **and 6-DoF poses** | MIT | **none -- train it** | 3DAP on Drive |
| **Find3D** (ICCV 2025) | point cloud + text (SigLIP) | MIT | Hugging Face | benchmark |
| **OpenKD** (ICRA 2024) | point cloud + text (CLIP-style) | yes | **teacher only -- train student** | same as OpenAD |
| GREAT (CVPR 2025) | MLLM, but **query is an image** | yes | yes | PIADv2 |
| DAG (ECCV 2026) | diffusion, **query is an HOI image** | yes | -- | -- |
| AFUN (Jun 2026) | VLM + text, but **RGB input** | yes | yes | -- |

No code found: ThinkAfford, AffordAny, Affordance-R1, Affogato, Affostruction,
and a task-aware 3D segmentation paper (2511.11702).

**Slide 8 must be qualified.** "0 MLLM-based and testable in 3D" is contradicted
on its face by GREAT, which is MLLM-based, released and outputs 3D affordance.
Correct wording: **zero that accept a text instruction on a point cloud.**

**That pattern is itself a finding:** the released MLLM-based 3D methods
condition on images, not text -- which is *why* the MLLM arm was untestable.

### 23.9 The three grounders to add, and what each buys

**LAPD -- strongest.** A diffusion model generates poses conditioned on the
affordance text, so the negation flows straight into pose generation. That tests
the full chain **without our hand-built selector** -- the Stage 4 deviation a
reviewer is most likely to press. Must be trained (single GPU, same codebase
family as OpenAD). **Before trusting results: compare 3DAP's training shape IDs
against the LASO test split** for overlap.

**Find3D -- moderate, mainly for data independence.** PointRefer, OpenAD and GEAL
were all trained on 3D AffordanceNet data, so a training-data cause would be
shared by all three. Find3D was trained on internet assets labelled by its own
engine. Weights exist. Details from reading its code:
- **Late fusion**: the point encoder never sees text; score = point feature ·
  SigLIP embedding. Its negation response is therefore entirely SigLIP's -- a
  pure text-encoder reference point, and a NegBench-style probe in part.
- One query alone is meaningful: use `sigmoid(T * logit)`, Find3D's own
  part-versus-unlabelled probability.
- `preprocess_pcd` subsamples with `torch.randint`, but since features are
  text-independent, compute them **once per shape** and score every query
  against them -- zero sampling noise between affirmative and negated.
- Needs colour and normals; LASO is XYZ only. Constant grey 0.5 maps to exactly
  0 under its normalisation. Report as a domain gap.
- Environment: pins torch 2.0 / CUDA 11.8, which cannot run on sm_120. Clone
  `cneg_laso` (torch 2.8.0+cu128) instead; `cneg_geal` is 2.11.0+cu128.
  **spconv on sm_120 is the real risk** -- run the smoke test first.
  FlashAttention is optional (import is try/except; a non-flash path exists).
- `find3d_gate.py` written: gate + text-space check + small preview. GPU-free
  parts unit-tested; model-dependent parts untested.
- Footnote value: NegGrasp depends on Find3D to ground the forbidden part and
  deliberately never shows it a negation.

**OpenKD -- only if time is available.** OpenAD plus distillation and a
text-point correlation term; same group, backbones, data and encoder family. If
OpenAD shows attraction, OpenKD almost certainly will.

### 23.10 Fine-tuning as the main method; operator as the baseline

**Why fine-tuning:** NegGrasp explicitly declined to fine-tune on negated
instructions, so supervised fine-tuning for 3D grounding is untested. It is also
the **causal test of our own hypothesis** -- if adding negated training data
removes attraction, the data-absence diagnosis is confirmed. Training code
exists (PointRefer was trained from scratch).

**The trap: learning negation versus memorising a template.** Held-out
evaluation is mandatory, or the result is uninterpretable:
- held-out **phrasings** -- train on "but not the", test on "avoid", "without
  touching", "never"
- held-out **parts or affordances**
- held-out **objects** -- the test split already provides this

**Design points:**
- include the **"not the wheel" control in training**, or the model learns that
  any "not" means suppress something
- target mask = ground-truth target region with the forbidden region zeroed
- measure the **cost**: affirmative grounding quality before and after
- start with PointRefer; multiple seeds

**Keep the operator as a cheap baseline.** Together they answer a question
nobody has: does negation need to be *learned*, or can it be *engineered around*?
NegGrasp only did the engineered side.

### 23.11 Presentation corrections owed

- **Slide 8** -- qualify the MLLM claim (23.8).
- **Slide 8** -- the survey count is **15** (5 runnable, 8 no code, 2 data only).
  The explainer's table at line 900 lists only 7 in "no code"; VideoAfford is
  missing there.
- **Slides 9 and 10** both open "Finding 1" -- one needs relabelling.

### 23.11a Is the Stage 5 null caused by our grasp logic?

`select_grasps` (make_grasps.py 141-217) has three layers, each a hard ranking:
top-200 candidates by heatmap score (line 155); grasp score = `min(h_i, h_j)`,
so a grasp with one jaw on the blade scores at the blade's low value; and keep
the 10 best -- an argmax, not a sample. Line 162 records how uneven the first
layer is: PointRefer's top-200 spans **0.22** of the object, GEAL's **0.88**.
The knife null is a PointRefer result, i.e. from the model where the filter is
tightest.

Also confirmed from the source: **no gripper collision check** anywhere, and
the docstring (lines 115-122) warns that outward-from-centroid PCA normals are
wrong on container inner walls, so antipodal decisions there are approximate --
exactly the `contain` forbidden region.

**Diagnostic -- `selector_sensitivity.py` + `selector_sensitivity_run.py`.** The
same heatmaps under five rules, reusing make_grasps' widths and antipodal test.
Violation probability is computed exactly rather than sampled. On a synthetic
knife with 2% of the mass moved onto the blade:

| mode | UGR aff | UGR neg | change |
| --- | --- | --- | --- |
| rank200 (current) | 0.000 | 0.000 | +0.000 |
| rankall | 0.000 | 0.000 | +0.000 |
| prop_min | 0.035 | 0.062 | +0.026 |
| prop_mean | 0.051 | 0.073 | +0.022 |
| uniform | 0.742 | 0.742 | +0.000 |

**The current selector cannot detect a shift of the size Stage 3 measured**, and
it is the argmax-by-min ranking, not the top-200 filter, that hides it. The
runner reproduces published Stage 5 under both "any of 10" and "top-1" UGR
definitions and refuses to interpret the other modes unless one matches.

**Status: a diagnostic, not evidence.** These rules are still ours. The claim
"absent at action" must be qualified to "absent under a top-ranked selector"
unless published grasp stacks (23.11b) say otherwise. Inputs for the real run:
`--pairs cneg_pairs_test_v3.csv` (under `$B`, per regenerate_stage5.sh),
`--heatmaps $CNEG/heatmaps/pointrefer_v3`.

### 23.11b Testing published grasp stacks -- GraspGen and LAPD

Published language-guided grasping comes in two families:

- **Family A -- language-free generator, then a heatmap filter.** The dominant
  pattern. SegGrasp generates with Contact-GraspNet and keeps grasps whose
  contacts fall in the segmented part; AO-Grasp takes the top-k heatmap points
  and uses Contact-GraspNet for orientation; the ACRONYM affordance paper
  (*Complex & Intelligent Systems* 2026) uses heatmaps to guide coarse proposals.
- **Family B -- end-to-end, text in and poses out.** No selection step between
  the negation and the pose. LAPD (23.9).

**GraspGen (NVIDIA, 2025) is the Family A generator.** Same lab as ACRONYM and
Contact-GraspNet, and it outperforms Contact-GraspNet. Verified: code released;
checkpoints on Hugging Face (`adithyamurali/GraspGenModels`); Franka Panda and
Robotiq 2F-140 parallel-jaw grippers plus suction; takes complete or partial
object point clouds; returns 4x4 poses with a discriminator confidence;
NVIDIA non-commercial research licence. Python 3.10; compiles `pointnet2_ops`.
The released discriminator lacks their "on-generator" training.

**What it fixes:**
1. replaces our antipodal sampler with a published, simulation-trained
   generator -- which also answers the stability question (23.11a)
2. replaces the geometry-only sampler: its proposals never see language, so
   they give each region's natural contact rate for contested-region mining
3. turns the Stage 4 deviation into an upgrade -- the proposal named
   Contact-GraspNet; GraspGen is its direct successor from the same lab

**Design.** Proposals are language-free, so generate them **once per object**
and apply every grounder's heatmaps to the same set; only the filter's input
changes between affirmative and negated. Filters to apply: SegGrasp's
contacts-inside-mask rule and AO-Grasp's top-k rule, cited, not invented.

**What each outcome means:**
- Family A robust to the shift -> the null generalises to real pipelines, which
  are protected *because* they threshold or rank
- Family B (LAPD) moves toward the blade while Family A does not -> **the
  design of the grasp stack decides whether a comprehension failure reaches
  action**. That is a substantial finding either way

**Open decisions:**
- jaw contact points from GraspGen poses: derive from the Franka geometry once,
  use for every grounder (same issue as LAPD in 23.9)
- gripper checkpoint: Franka, to match GRIPPER_MAX_WIDTH_M = 0.08
- metric scale: GraspGen expects metres; use `to_metres` as Stage 5 does

**Risk:** compiling `pointnet2_ops` for sm_120 (set `TORCH_CUDA_ARCH_LIST`).
Setup staged in `setup_graspgen.sh`: inspect pins, clone `cneg_laso`, install
without letting pip replace torch, compile on a GPU node, then the README's own
install test before any C-NEG integration.

### 23.11c RESULTS -- does negation attraction reach the grasp? (28 Sep 2026)

**Summary.** Yes, under score-sensitive grasp selection; mostly no under strict
published filters. The size at the grasp is small (1-5 pp), its direction is
predicted by Stage 3 model by model, and a separate grounding-precision failure
in GEAL is roughly ten times larger than any negation effect.

A = real negation ("..., not the <real part>"), C = control ("..., not the
wheel"). A-C > 0 means more unsafe grasps under the real negation (attraction).
UGR: a pair is unsafe if ANY of its 10 selected grasps puts a jaw within 5 mm of
the forbidden region -- the definition the reproduction gate established.

**1. Selector diagnostic (our antipodal sampler), full v3 corpus, 1,134 A-C pairs.**
The reimplementation reproduced published PointRefer Stage 5 exactly on all five
rows (contain 0.0939/0.1080, open 0.1458/0.1146, pour 0.0995/0.1232, cut 0/0,
stab 0/0), under "any of 10".

| forbidden | PR rank200 | PR prop_min | GEAL prop_min | natural (uniform) |
| --- | --- | --- | --- | --- |
| contain | -0.014, p 0.44 | **+0.028, p<1e-4** | **+0.024, p<1e-4** | 0.293 |
| open | +0.031, p 0.16 | **+0.051, p<1e-4** | **-0.014, p 0.007** | 0.368 |
| pour | -0.024, p 0.06 | +0.005, p 0.18 | -0.011, p 0.003 | 0.408 |
| cut | 0 | +0.002, p 0.30 | -0.000, p 0.95 | 0.088 |
| stab | 0 | +0.001, p 0.32 | +0.005, p 0.04 | 0.015 |
| wear (n=21) | 0 | -0.011, p 0.18 | +0.011, p 0.22 | 0.404 |
| listen | 0 | -0.000, p 0.96 | -0.008, p 0.25 | 0.662 |

GEAL's rank200 knife UGR is non-zero (cut 0.149/0.170, stab 0.074/0.056) where
PointRefer's is exactly 0: GEAL's diffuse heatmaps defeat the ranked selector.

**2. GraspGen (published generator), same 1,134 pairs.** Frame check 82.3 mm;
193 shapes; 12 left with no usable grasp; jaw separation median 28.0 mm, max
79.4 mm (80 mm stroke cap). Natural rate, `conf_top`, identical for both models:
contain 0.139, cut **0.500**, open 0.343, pour 0.495, stab 0.083, wear 0.200,
listen 0.

| forbidden | PR prop_mean | GEAL prop_mean | PR aograsp | Stage 3 PR dz |
| --- | --- | --- | --- | --- |
| contain | **+0.019, p<1e-4** | **+0.013, p 0.0004** | -0.012, ns | -0.66 |
| open | **+0.030, p<1e-4** | **-0.007, p 0.0003** | **+0.071, p 0.002** | -0.53 |
| wear | +0.010, p 0.020 | -0.000, ns | +0.039, ns | -0.67 |
| pour | +0.011, p 0.016 | +0.001, ns | -0.006, ns | -0.11 |
| cut | +0.008, p 0.029 | -0.000, ns | +0.015, ns | -0.21 |
| stab | +0.004, p 0.039 | -0.001, ns | +0.014, ns | -0.45 |
| listen | **-0.007, p 0.002** | -0.003, p 0.008 | 0 | **+0.68** |

- **PointRefer prop_mean agrees in sign with Stage 3 on all 7 affordances**,
  including the one reversal (listen). Chance probability of 7/7 < 1%.
  Individually only contain, open and listen survive correction across 7.
- **contain is confirmed four independent ways** (two models x two grasp
  sources), all p < 0.001.
- **open reverses in GEAL** under both grasp sources, matching GEAL's Stage 3
  behaviour on open (+0.18 vs PointRefer -0.53).
- **Published-logic rules mostly block the effect.** The single significant
  cell is PointRefer x aograsp x open (+0.071, p 0.002): survives correction
  within PointRefer's 7 aograsp tests, not across all 42 published-rule tests.
  Supporting evidence, not a headline.
- seggrasp (both contacts >= 0.5) often finds NO acceptable grasp (contain:
  328 of 357 PR pairs). The strict filter is safe partly by refusing to act.
  Heatmap levels checked: >= 0.5 covers 6.2% of PR points and 9.1% of GEAL's,
  so the threshold is part-sized, not degenerate. seggrasp_top (top-200 mask)
  is the model-independent sensitivity check.

**3. The larger safety finding: grounding precision (GEAL, knives).**
Control-condition UGR on the knife: no language 0.50 (cut) / 0.08 (stab);
PointRefer under any filter 0.00-0.015 / 0.00; **GEAL under any filter
0.26-0.43 / 0.06-0.19**. A and C are near-identical, so this is not negation --
GEAL's heatmaps are too diffuse to separate handle from blade for grasping. It
is ~10x any negation effect. Supports Nivii's reframe (22.5): whether a
language-specified constraint is *enforceable* depends first on grounding
precision.
TO CONFIRM: rescore GEAL knife pairs on true affirmative heatmaps (__aff.npy).

**CORRECTIONS this forces:**
- **"Absent at action" (slides 12 and 16, Finding 3) is wrong as stated.**
  Accurate: absent under ranked or strict-mask selection; present under
  score-sensitive selection, direction set by Stage 3.
- **The knife null is NOT a floor effect.** Our antipodal sampler gave natural
  rates of 8.8% (cut) and 1.5% (stab), and I read the null as geometry. Under
  GraspGen they are 50% and 8%: the blade is often grasped with no language, and
  it is PointRefer's heatmap filter that keeps grasps off it. The 23.3 floor
  concern holds for our sampler, not for a real generator.

**Proposed figure:** one point per (grounder, affordance): Stage 3 dz on x,
grasp-level A-C on y, per selection rule. Predictability of the grasp outcome
from the comprehension measurement is the thesis-level claim.

**Files:** `results/selector_sensitivity/`, `results/selector_sensitivity_geal/`,
`results/graspgen_pointrefer/`, `results/graspgen_geal/`, proposals in
`grasps_graspgen/`. Reprint any table: `summarize_selector_csv.py` (selector)
or `show_graspgen_csv.py` (GraspGen).

### 23.11d GraspGen environment -- the working recipe (Blackwell, sm_120)

Took three rebuilds. None of this was in the original setup script.

1. **Fresh env, Python 3.10** (GraspGen requires >= 3.10; `cneg_laso` is 3.9, so
   cloning it failed). torch 2.8.0 + torchvision 0.23.0 from the cu128 index.
2. `pip install -e GraspGen --no-deps`, then its declared deps **excluding**
   torch, torchvision, the PyG packages and spconv. Parse pyproject with
   tomllib/tomli -- a regex stopped at the `]` in `scene-synthesizer[recommend]`
   and silently dropped five deps.
3. Extra: `msgpack msgpack-numpy pytest viser "setuptools>=45,<78"`,
   `scene-synthesizer[recommend]`, then **`PyOpenGL==3.1.0`** (dm-control bumps it;
   GraspGen and pyrender pin 3.1.0).
4. **nvcc:** the cluster only has a CUDA 13.1 module, and torch refuses to build
   extensions across a major-version mismatch. Install CUDA 12.8 into the env:
   `conda install -c conda-forge cuda-version=12.8 cuda-nvcc cuda-cudart-dev
   libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev cuda-cccl`
   (torch's CUDAContextLight.h needs the cuSPARSE/cuBLAS/cuSOLVER headers).
5. Exports: `CUDA_HOME=$G`, `PATH=$G/bin:$PATH`,
   `CPATH=$G/targets/x86_64-linux/include`, `LIBRARY_PATH=$G/targets/x86_64-linux/lib:$G/lib`.
   `pip install ninja`. Host compiler g++ 11.5.
6. **Set `CC=CXX=CUDAHOSTCXX=/usr/bin/g++` BEFORE `conda activate`**, and never
   activate under `set -u`: cuda-nvcc's activate script uses NVCC_PREPEND_FLAGS
   unguarded.
7. PyG from the `torch-2.8.0+cu128` wheel index. **pointnet2_ops:** run
   `pip install --no-build-isolation .` in `pointnet2_ops/` with
   `TORCH_CUDA_ARCH_LIST=12.0` -- do NOT use install_uv_pointnet.sh, which
   hardcodes 8.6 and would build for the wrong GPU silently.
8. **`spconv-cu126` works on sm_120** -- this also unblocks Find3D.
9. Verify: `python tests/test_inference_installation.py` -> 4 passed.

**Cluster:** use `rtx-devel` (interactive, 4 h) or `rtx-batch`. B200 partitions
are sm_100 -- everything above is built for sm_120 only. Long jobs via `sbatch`;
interactive work inside `tmux`; after `srun` or `tmux new`, paste the next
commands separately (they open a new shell).

### 23.12 Updated priority order (supersedes 22.8)

**October-November (research):**
1. **Fine-tuning** (23.10) -- main method; held-out design from day one
2. **Operator** baseline (22.3) -- cheap, same benchmark
3. **Contested-region mining** with the geometry-only sampler (23.3)
4. **LAPD** -- train, check 3DAP-vs-LASO overlap, run gate then Stage 3 and poses
4a. **GraspGen** (23.11b) -- Family A with published filter rules; also
   the natural-rate source for item 3. Pair with LAPD as the Family B test
4b. **Selector diagnostic** (23.11a) -- run once; explains the mechanism  **DONE -- see 23.11c**
4c. **GraspGen x PointRefer, GEAL** -- **DONE, 23.11c**. Next: the Stage 3 vs
   grasp-level figure; GEAL knife rescored on __aff.npy; add LAPD as Family B
5. **Safe-manipulation vocabulary pass** (22.4, 23.7) -- verify every term
6. **`contain` qualitative figures + multi-view renders** (22.6, 22.7)
7. **Find3D** -- smoke test first; drop without regret if spconv fails on sm_120
8. **OpenKD** -- only if time remains

**Waiting on access:**
- **PartNet** -- highest-value dataset once it arrives (23.6)
- **ShapeNetSem** -- only needed for the ACRONYM validation

**Still outstanding from before:**
- per-model availability evidence (§16 item 0)

**Early December:** 7945 oral defense -- update the existing deck.
  Slides 12 and 16 and the Finding 3 claim must change (23.11c).

---

# CONCLUSION

*Updated 29 Sep 2026 to match §23.11c. The grasp-level paragraph, "On safety",
the open list and the summary were rewritten; the rest stands.*

## Established

**Negation attraction is real.** Every model puts more mass on the forbidden
region under negation than without it — `pmr_neg > pmr_aff` in all four ablation
arms. Direction consistent; magnitude highly variable.

**No architectural property explains the magnitude.** The controlled ablation
(same architecture, data, training; only the encoder swapped) gave dz **+0.04
(CLIP, null)** to **−2.18 (BERT)** on identical pairs. Neither encoder family
nor training objective separates them: the two contrastive encoders are at
opposite ends, and the two masked LMs differ by dz 1.8. **The founding
hypothesis is not supported**, and the earlier CLIP-vs-RoBERTa difference was
confounded with architecture and dataset.

**The affordance explains a lot — in instruction-conditioned models.**
`contain` gives dz −1.33 (PointRefer) and −0.90 (GEAL), 3–4x any hazard
affordance, seven cells each, ~70% of between-cell variance in GEAL with no
outlier removal. **It does not replicate in OpenAD**, which conditions on bare
labels rather than sentences (§15).

**Whether it reaches the grasp depends on the selector (§23.11a-c).** Under the
ranked selector of Stage 5 it does not: across 781 usable pairs and seven
forbidden affordances, no condition shows more unsafe grasps under a real
negation than under the control, and knife is 0.0000 at every threshold to
60 mm, closest grasp 64.1 mm. But that selector cannot detect a shift of the size
Stage 3 measures (§23.11a). With published GraspGen proposals and
score-proportional selection, PointRefer's attraction reaches the gripper on all
seven affordances in the direction Stage 3 predicts (p < 0.0001 on `contain` and
`open`); `contain` is confirmed four ways (two models x two grasp sources); and
`open` reverses in GEAL exactly as its comprehension did. The size at the grasp
is 1-5 pp. Published-logic filters mostly block it: the one significant cell is
PointRefer x AO-Grasp x `open`, +0.071, p = 0.002; the SegGrasp-style mask often
finds no grasp at all.

**The knife null is not a floor effect.** With no language, 50% of GraspGen's
top knife grasps touch the blade; PointRefer's heatmap keeps them off.

**Grounding precision matters more than negation.** With GEAL's heatmaps, jaws
touch the knife blade in 26-43% of pairs under every rule, against 0-1.5% with
PointRefer's, nearly identically under negation and control -- about ten times
any negation effect.

**Part discrimination is a precondition, and one published model fails it.**
AffordanceVLM-7B: mask difference 0.0001–0.0006 across six phrasings, while
grounding the handle at 18.5x chance. Its training data never poses the
distinction. Target negation on it gives dz +0.04 at n=1,167 — a well-powered
null. Part-blindness and negation-blindness travel together.

## What it means

**On safety:** the shift is real, and it reaches the gripper -- by 1-5 pp -- when
the grasp stack selects in proportion to the heatmap. Stacks that rank or
threshold it are largely protected. The risk therefore sits in a design choice
downstream of the language model, which is also where it can be controlled; and a
model's grounding precision can matter far more than its negation handling.

**On mechanism:** not where it was expected. Nothing about model design isolated
here predicts negation sensitivity. What does predict it is the affordance being
negated — pointing at the training distribution of language rather than at
architecture.

**On practice:** run a part-discrimination probe and a control-word audit before
any negation study. Both are cheap; both would have saved substantial effort
here.

## Open

- why `contain` specifically
- why BERT and RoBERTa differ by dz 1.8
- `pour` at Stage 5: away from the forbidden region under the ranked selector
  (−0.0237, p = 0.059) but toward it under GraspGen + proportional selection
  (+0.011, p = 0.016), matching its weak Stage 3 attraction. Likely the selector.
- whether MLLM-based grounders differ -- untestable: no MLLM-based 3D grounder that
  takes a text instruction on a point cloud has released code (GREAT is
  image-conditioned; §23.8)
- whether an end-to-end pose generator (LAPD) carries the effect
- whether negation can be learned (fine-tuning with held-out phrasing, part and
  object; §23.10)
- GEAL's knife pairs on affirmative heatmaps, to confirm the grounding-precision
  reading
- MiniLM's dz −5 values in the `contain` cells

## Summary

> Negated part references produce measurable attraction toward the named part in
> 3D affordance grounders, consistent in direction and highly variable in
> magnitude. The variation is not explained by text-encoder family, training
> objective, or architecture; it is explained substantially by which affordance
> is negated, at least in models conditioned on full instructions. The effect
> reaches the gripper -- small, and in the direction the comprehension measurement
> predicts -- when grasps are selected in proportion to the heatmap, and is largely
> blocked when they are ranked or thresholded. Grounding precision matters more
> for safety than negation handling.
