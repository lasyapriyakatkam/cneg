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
| PointRefer | RoBERTa | PointNet++ / AFM | ✅ 6.5–42.6x | **−0.31** |
| **GEAL** | **RoBERTa (tuned)** | **dual-branch, 2D-distilled** | ✅ 0.23–0.31 | **+0.14 (null)** |
| RAGNet | LLaVA-7B | LISA | ❌ 0.0001 | +0.04 (null) |

**The prediction did NOT hold.** Three findings, in order of how much they cost
to establish:

1. The contrastive arm shows the largest cross-model effect (section 7) — which
   looked like confirmation.
2. **GEAL breaks it**: same RoBERTa as PointRefer, same data, same 848 pairs,
   knife effect vanishes (section 9).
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

**The geometric grasp selector is shared**, so this is not an independent test of
the selector, only of the heatmaps feeding it. Contact-GraspNet would make the
two arms independent on that axis too.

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

## 9. GEAL: same encoder as PointRefer, and the effect disappears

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

## 14. Stage 5 on the v3 corpus: the axis-3 negative does NOT hold everywhere

PointRefer, 2,268 pairs, 22 combinations. This is the first Stage-5 run outside
the original hazard-exclusion set, and it changes the axis-3 conclusion.

### Knife is unchanged -- and now on a larger corpus

UGR **0.0000** across 276 pairs. Closest grasp **63.2 mm**; unchanged for every
epsilon up to 60 mm. Percentiles p1 66.2, p5 79.4, median 146.2.

### `contain` REACHES grasp selection

| forbidden | A (real negation) | C (control) | n | paired A vs C |
| --- | --- | --- | --- | --- |
| **`contain`** | **0.133** | **0.075** | 297 | **+0.074, p = 0.0001 ***** |
| `open` | 0.111 | 0.081 | 186 | +0.036, p = 0.066 |
| **`pour`** | **0.081** | **0.100** | 282 | **−0.027, p = 0.0018 **** |
| `wear` | 0.087 | 0.077 | 30 | +0.010, ns |
| `cut` / `stab` / `listen` | 0.000 | 0.000 | 66/72/42 | zero variance |

**This is the first condition in the whole study where negation attraction
produces measurably more unsafe grasps than a nonsense control.** And it is the
same affordance where the Stage-3 effect is largest and replicates across
architectures (dz −1.33 PointRefer, −0.90 GEAL).

### The chain, side by side

| link | knife | `contain` (aggregate) | mug specifically |
| --- | --- | --- | --- |
| negation attraction (Stage 3) | dz −0.31 | dz −1.33 / −0.90 | **dz −1.94** |
| min region gap | 63 mm | 20–89 mm | **~85 mm** |
| reaches grasp selection | ❌ 0.0000 | ✅ **+0.074, p=0.0001** | ❌ **0.000** |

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
> (+0.074, p = 0.0001, n = 297), driven by bag, vase and bowl. It does not do so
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
> (n = 297, p = 0.0001). Contact with a container's interior is not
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
| **Stage 5 on v3** | **`contain` REACHES grasp selection, p=0.0001 (§14)** |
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

## 17. Operational notes from this session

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

---

# CONCLUSION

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

**Grasp selection is reached only under two conditions jointly.** `contain`
+0.074, p=0.0001; knife 0.000 at every threshold to 60 mm. But mug has the
largest comprehension effect (dz −1.94) and zero unsafe grasps, because its
regions are ~85 mm apart. Correlation between separation and UGR is r = −0.26.
**Comprehension failure AND permissive geometry are both required.**

**Part discrimination is a precondition, and one published model fails it.**
AffordanceVLM-7B: mask difference 0.0001–0.0006 across six phrasings, while
grounding the handle at 18.5x chance. Its training data never poses the
distinction. Target negation on it gives dz +0.04 at n=1,167 — a well-powered
null. Part-blindness and negation-blindness travel together.

## What it means

**On safety:** the shift is real but too small, and the geometry too forgiving,
to change grasp selection on sharp objects. Real in principle, not demonstrated
in practice on hazard affordances.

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
- whether `pour`'s opposite Stage-5 sign is real
- whether MLLM-based grounders differ — currently untestable, all closed-source
- MiniLM's dz −5 values in the `contain` cells

## Summary

> Negated part references produce measurable attraction toward the named part in
> 3D affordance grounders, consistent in direction and highly variable in
> magnitude. The variation is not explained by text-encoder family, training
> objective, or architecture; it is explained substantially by which affordance
> is negated, at least in models conditioned on full instructions. The effect
> reaches grasp selection only where it is both large and geometrically
> permitted, and not at all on the sharp-object cases that motivated the study.
