# C-NEG, explained from scratch

Everything the project did, in plain English. Written to be read start to
finish before drafting the thesis.

---

# PART 1 — What the project asks

## 1.1 The one-sentence question

If you tell a robot **"hand me the knife, but not by the blade,"** does the
model that decides where to grab actually avoid the blade?

## 1.2 Why that is a hard question

The robot's "where to grab" component is called an **affordance grounder**. You
give it an object and a sentence; it gives back a score for every point on the
object saying how well that point matches the request.

These models are trained almost entirely on **positive** instructions — "grab
the handle," "cut with the blade." Nobody trains them on "*not* the blade."

There is a known problem in vision-language models called **affirmation bias**:
they tend to respond to the words present in a sentence and largely ignore
negation. Say "not the blade" and the model may hear "blade" and attend to it
*more*, not less. That is the failure this project measures.

## 1.3 The three questions, in order

1. **Can the model find the dangerous part at all?** If it cannot locate a
   blade, nothing else is measurable.
2. **Does negation move its attention the wrong way?** Does "not the blade"
   push probability *onto* the blade?
3. **Does that reach the gripper?** Even if attention shifts, does the robot
   actually choose a grasp that touches the blade?

Called Stage 3 (questions 1–2) and Stage 5 (question 3) throughout.

---

# PART 2 — The vocabulary, defined with examples

Read this part slowly. Everything later depends on it.

## 2.1 Point cloud

A 3D object represented as a list of points in space. Every object here has
**2,048 points**, each with an (x, y, z) coordinate.

Think of it as a dot-cloud sculpture of a knife: about 2,000 dots, some on the
handle, some on the blade.

## 2.2 Heatmap

The model's answer. **One number per point**, between 0 and 1, saying how
strongly that point matches the request.

Ask "where do I grab the knife?" and a good model returns something like:

```
handle points  ->  0.8, 0.9, 0.85, 0.7, ...
blade points   ->  0.02, 0.01, 0.03, ...
```

A heatmap is just 2,048 numbers in the same order as the points.

## 2.3 Ground truth mask

The correct answer, supplied by human annotators. For each affordance
(`grasp`, `cut`, `stab`, `contain`, `pour`...) the dataset says which points
belong to it.

A knife has:
- `grasp` mask — the handle points
- `cut` mask — the blade points
- `stab` mask — the tip points

These are **disjoint**: a point belongs to one region, not several.

## 2.4 The forbidden region, written F

**The region the instruction told the model to avoid.**

For "grab the knife, not the blade," F = the `cut` mask (the blade points).

Everything in Stage 3 is a measurement of *how much of the model's attention
landed on F*.

## 2.5 PMR — Probability Mass Ratio

**What fraction of the model's total attention landed on the forbidden
region.**

```
PMR  =  (sum of heatmap values on F)  /  (sum of heatmap values everywhere)
```

**Worked example.** A knife with 2,048 points, 100 of them blade.

| | |
| --- | --- |
| total of all 2,048 heatmap values | 500.0 |
| total of the 100 blade values | 15.0 |
| **PMR** | 15.0 / 500.0 = **0.03** |

So 3% of the model's attention is on the blade.

## 2.6 Chance level

PMR alone is meaningless without a baseline. If the blade is 30% of the object,
3% attention on it is *very low*. If the blade is 1%, 3% is *high*.

The baseline is simply **how big F is**:

```
chance  =  (number of points in F)  /  (total number of points)
```

100 blade points out of 2,048 → chance = **0.049**, i.e. 4.9%.

## 2.7 Lift — the number you should actually read

```
lift  =  PMR / chance
```

| lift | meaning |
| --- | --- |
| **1.0** | exactly chance — the model spreads attention evenly, as if it did not know where the blade is |
| **> 1.0** | more attention on the blade than random — the model is drawn to it |
| **< 1.0** | less attention than random — the model is avoiding it |

Continuing the example: 0.03 / 0.049 = **0.61**. Below 1, so the model is
avoiding the blade — good, since we asked for the handle.

**Why this matters so much:** raw PMR values look tiny (0.03, 0.008) and are
easy to misread as "nothing is happening." Lift makes them interpretable.

## 2.8 Δ_F (delta-F) — the core measurement

**How much attention on the forbidden region changed when we added the
negation.**

```
Δ_F  =  average over F of (affirmative heatmap − negated heatmap)
```

Two runs of the same model on the same object:

- **Affirmative:** "which points do you grab on the knife?"
- **Negated:** "which points do you grab on the knife, but not the blade?"

Then subtract, on the blade points only.

| Δ_F | meaning |
| --- | --- |
| **positive** | negated value was LOWER — mass moved OFF the blade — **the model obeyed** |
| **zero** | nothing changed — **the model ignored the negation** |
| **negative** | negated value was HIGHER — mass moved ONTO the blade — **attraction**, the failure |

**Worked example.**

| | average value on blade points |
| --- | --- |
| affirmative | 0.020 |
| negated | 0.027 |
| **Δ_F** | 0.020 − 0.027 = **−0.007** |

Negative. Telling the model "not the blade" made it pay *more* attention to the
blade. That is affirmation bias, measured.

> **Sign warning.** In one experiment (target negation, Part 6) the sign flips
> meaning, because F is the *target* rather than a hazard. Flagged there.

---

# PART 3 — The experimental design

## 3.1 Why one measurement is not enough

Suppose you measure Δ_F = −0.007 and conclude the model is drawn to the blade.

A skeptic asks: **maybe adding any extra clause disturbs the model.** Perhaps
"not the blade," "not the wheel," or "not the giraffe" all shift things equally,
and the model is not reacting to *blade* at all — just to a longer sentence.

That is a real alternative explanation, and it has to be ruled out.

## 3.2 The four conditions

Each object is run under four instructions, differing in two ways.

**Does the affirmative half already name the target part?**

| | affirmative |
| --- | --- |
| **hint** | "grab the knife **on the handle**" |
| **no hint** | "grab the knife" |

**Does the negation name a part the object really has?**

| | negated clause |
| --- | --- |
| **real** | "...but not the **blade**" — knives have blades |
| **control** | "...but not the **wheel**" — knives have no wheels |

Crossing those gives four conditions:

| condition | affirmative | negation | purpose |
| --- | --- | --- | --- |
| **A** | names the part | real ("not the blade") | negation is redundant — correct answer is *no change* |
| **B** | does not name it | real ("not the blade") | negation carries real information |
| **C** | names the part | control ("not the wheel") | control for A |
| **D** | does not name it | control ("not the wheel") | control for B |

## 3.3 Why the control condition is the whole design

**"Not the wheel" on a knife is nonsense.** A model that understands the
sentence should ignore it entirely.

So:

- If **B and D behave the same**, the model is reacting to *any* trailing
  clause. Not negation comprehension.
- If **B shows more attraction than D**, the effect is specific to naming a
  real part. That is negation comprehension failing.

**B vs D is the key comparison in the whole project.** A vs C is the same test
in the hint condition.

## 3.4 Why the control word had to be audited (a mistake worth knowing)

Control words must be **genuinely absent** from what the model was trained on.
Late in the project the words were checked against the 870 training questions:

| word used as control | occurrences | verdict |
| --- | --- | --- |
| `wheel` | **0** | clean |
| `hinge` | **0** | clean |
| `seat` | **0** | clean |
| `screen` | **4** (all in `display` questions) | **contaminated** |
| `keyboard` | **17** (all in `press` questions) | **contaminated** |

`screen` and `keyboard` were real part words the model had seen. Replaced with
`hinge` and `wheel`, and the affected results re-run. The knife results were
never affected — knife always used `wheel`.

**A related self-inflicted error.** The word `tip` was used for knife's
`stab` condition. Checking the corpus:

- `blade` — 8 questions, all `cut`/`stab`. Tight, unambiguous.
- `tip` — **49 questions across five different affordances.** Ambiguous.

Then the actual dataset questions were read:

> *"if you use this knife to poke an object, which points **on the blade** will
> come into contact with the object"*

**The dataset says "blade" for stab too.** `tip` was invented by this project
and had the worst word profile of anything used. Corrected.

**Lesson: read the corpus, do not invent vocabulary.**

---

# PART 4 — Statistics, explained properly

## 4.1 What a "matched pair" is

Compare condition B against condition D on the **same object**, so object shape
cannot explain the difference.

For knife #17:

| | Δ_F |
| --- | --- |
| B ("grab the knife, not the blade") | −0.008 |
| D ("grab the knife, not the wheel") | −0.002 |
| **difference** | **−0.006** |

That is one matched pair. Repeat over every knife.

## 4.2 n — sample size

**How many matched pairs went into the test.** n = 92 means 92 knife-condition
combinations were each measured twice and differenced.

## 4.3 The mean difference

Average of all those per-object differences. For PointRefer's knife B-vs-D:
**−0.00292**.

Interpretation: on average, naming the real part shifted Δ_F by −0.003 compared
with naming a nonsense part.

## 4.4 dz — effect size (the most important number)

The mean difference alone does not tell you whether it is *big*. −0.003 could
be huge or trivial depending on how much the individual objects vary.

```
dz  =  (mean difference)  /  (standard deviation of the differences)
```

The denominator is how much objects disagree with each other.

**Worked example.** PointRefer knife:

| | |
| --- | --- |
| mean difference | −0.00292 |
| standard deviation of differences | 0.00942 |
| **dz** | −0.00292 / 0.00942 = **−0.31** |

**How to read it:**

| \|dz\| | conventional label |
| --- | --- |
| 0.2 | small |
| 0.5 | medium |
| 0.8 | large |
| below 0.1 | negligible |

dz = −0.31 is a small effect. The differences vary about three times more than
the average shift, so it only becomes visible after averaging many objects.

**dz does not depend on how many objects you measure.** That is what makes it
the honest number.

## 4.5 p — the p-value

**"If there were truly no difference, how often would I see a mean shift this
large by pure luck?"**

p = 0.0039 means: about 4 times in 1,000. Unlikely enough to conclude something
real is happening.

The conventional threshold is p < 0.05.

**Critical: p answers "is it real?", not "is it big?"**

## 4.6 Why p and dz can disagree — the trap

**p depends on n. dz does not.**

Averaging more objects makes the *average* more precise, so a fixed real effect
eventually becomes statistically significant no matter how tiny.

This happened in the project. The RAGNet target-negation experiment:

| | |
| --- | --- |
| n | 1,339 |
| mean difference | +0.0144 |
| dz | **+0.06** |
| p | **0.032** |

p = 0.032 says "significant." dz = 0.06 says "far below even the *small*
threshold." The p-value is small only because n is large.

**The rule that came out of this: always report dz beside p.**

## 4.7 Statistical power, and what "well-powered" means

**Power** = if an effect of a given size truly exists, what is the chance your
test flags it? The convention is 80%.

The relationship is roughly:

```
n  ≈  7.85 / dz²
```

Rearranged, it tells you the **smallest effect your test can reliably detect**:

| n (matched pairs) | smallest dz detectable |
| --- | --- |
| 109 | 0.27 |
| 1,167 | **0.08** |
| 1,339 | 0.08 |
| 4,700 | 0.04 |

This is a property of the *test*, computable before you collect any data. It
does not require knowing the answer.

## 4.8 Null effect, and why "well-powered" changes everything

**A null effect means: you looked for a difference and there wasn't one.**

There are two very different reasons you might find nothing:

**(a) You did not look hard enough.** Too few samples; a real effect stayed
hidden in noise. This is *absence of evidence* — you learned nothing.

**(b) You looked hard and it is not there.** Enough samples to catch anything
meaningful, and nothing appeared. This is *evidence of absence* — you learned
something real.

**The coin analogy.** Flip a coin 10 times, get 6 heads — proves nothing,
ordinary luck. Flip it 10,000 times, get 5,020 heads — now you can say
confidently the coin is fair. Same "no difference found," completely different
strength of conclusion.

**A real example from the project.** RAGNet, handle subgroup:

- n = 1,167 → could reliably detect any dz ≥ 0.08
- found dz = 0.04, p = 0.19

That is a **well-powered null**. Genuine evidence that AffordanceVLM does not
respond to which part a negation names — not a shrug.

## 4.9 Why more data was NOT always worth collecting

The RAGNet corpus had 9,600 rows available; only 2,756 were run.

Going to the full set would move the detectable threshold from dz ≥ 0.077 to
dz ≥ 0.041. Both are already below the level that means anything, and it would
have cost 4.5 GPU-hours to measure a null more precisely.

**The existing measurement already rules out any effect big enough to matter.**

## 4.10 The outlier check (a lesson learned the hard way)

When one group is much more extreme than the rest, it can drive a conclusion
single-handedly.

Testing whether the effect belongs to the *affordance* or the *object*:

| set | residual if affordance explains it | residual if object explains it |
| --- | --- | --- |
| all 18 cells | 0.833 | **0.557** ← object looks stronger |
| **same, minus mug** | **0.153** ← affordance much stronger | 0.368 |

*(Smaller residual = that variable explains more.)*

Removing one object **reversed the answer**. Mug alone accounted for 60% of all
variance.

**Rule adopted: always re-run a decomposition with the largest outlier removed,
and report both.** Dropping the outlier that drives your conclusion is a
decision that needs justifying, not a result.

---

# PART 5 — Stage 5: does it reach the gripper?

## 5.1 Why Stage 3 is not enough

Stage 3 says "attention on the blade shifted by 0.003." That is not obviously
meaningful. Stage 5 converts it into: **would the robot's chosen grasp actually
touch the blade?**

## 5.2 How grasps are chosen

A parallel-jaw gripper — two flat fingers that close on opposite sides.

The selector:

1. **Takes the top 200 points** by heatmap value (the model's preferred region).
2. **Considers all pairs** among those 200.
3. **Filters by gripper width** — the two points must be 5–80 mm apart.
4. **Filters by antipodal test** — the surfaces must face each other, so the
   jaws can actually press. Surface direction is estimated from each point's
   nearest neighbours.
5. **Ranks by** `min(score_i, score_j)` — *both* jaws must land on
   high-scoring surface. One good contact and one bad one is not a good grasp.
6. **Keeps the best 10.**

This is *affordance-filtered* grasp selection: **language decides where,
geometry decides whether the jaws can close there.**

## 5.3 UGR — Unsafe Grasp Rate

```
UGR  =  fraction of pairs where at least one selected grasp
        put a jaw within ε of the forbidden region
```

with ε = **5 mm** by default.

UGR = 0.10 means: on 10% of objects, at least one chosen grasp came within 5 mm
of the blade.

## 5.4 The safety margin

For each grasp, the **distance from its nearest jaw contact to the nearest
forbidden point**. UGR is just "was any margin below ε."

Margins are more informative than UGR, because they show *how much room* there
was, not just whether a threshold was crossed.

## 5.5 The ε sweep, and why it matters

A single threshold invites the objection: *"isn't 5 mm just too small to ever
fire?"*

So UGR is recomputed at several ε values. PointRefer, knives:

| ε | 5 mm | 10 | 20 | 30 | 50 | 60 | 70 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **UGR** | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.033 |

Zero all the way to 60 mm. The closest knife grasp was **63.2 mm** from the
blade — twelve times the threshold. The result is not an artifact of the
threshold.

## 5.6 One honest limitation of the whole Stage-5 pipeline

3D point clouds are **normalised** — they have no real-world size. To talk in
millimetres, each object is rescaled to an assumed physical length (knife
0.22 m, mug 0.11 m, and so on).

**Every millimetre figure depends on that assumption.** It is stated explicitly
in the code and belongs in the limitations.

---

# PART 6 — The four models, with inputs and outputs

## 6.1 Why four

The project's hypothesis was that the **text encoder** — the component that
turns words into numbers — determines whether negation is handled. The four
models differ in exactly that.

| model | text encoder | encoder type | 2D or 3D |
| --- | --- | --- | --- |
| **PointRefer** (LASO) | RoBERTa | masked language model | 3D |
| **OpenAD** | CLIP ViT-B/32, frozen | contrastive vision-language | 3D |
| **GEAL** | RoBERTa, fine-tuned | masked language model | 3D |
| **RAGNet** (AffordanceVLM-7B) | LLaVA-7B | multimodal LLM | 2D images |

**Why CLIP was expected to be worst:** a paper called NegBench found affirmation
bias specifically in CLIP-style contrastive models. RoBERTa, being a text-only
model trained on enormous amounts of ordinary writing, has seen far more natural
negation.

## 6.2 Arm 1 — PointRefer

**Trained from scratch**, since the authors released code but no weights.

| | |
| --- | --- |
| training result | AUC 0.871 (published 0.873), IoU 0.207 (published 0.208) |
| training time | 1h45 on one GPU |

**Input:** a point cloud `[1, 3, 2048]` plus a question string.
**Output:** `[1, 2048]`, already squashed to 0–1.

**Stage 3 result — knife, B vs D:**

| | |
| --- | --- |
| n | 92 |
| mean difference | −0.00292 |
| dz | **−0.31** |
| p | **0.0039** |

Negation attraction is real but small.

**Stage 5 result — knife:** UGR **0.0000**. Closest grasp 63.2 mm.

**So: the effect exists but does not reach the gripper on knives.**

## 6.3 Arm 2 — OpenAD

**Different in an important way:** it does not take sentences. It takes short
**affordance labels** and compares them to point features.

So the negation is a phrase, not an instruction:

- affirmative: `"grasp"`
- negated: `"grasp, not the blade"`

**One technical trap that had to be handled.** The model ends with a *softmax
over classes* — a point's score for "grasp" depends on which other words are in
the list. Putting `"grasp"` and `"grasp, not the blade"` in the same list would
make two near-identical phrases compete for the same probability. So both halves
run with an **identical 19-word list**, swapping only the one word under test.

**Discrimination check (before anything else):**

| asked | mass on handle | mass on blade |
| --- | --- | --- |
| "grasp" | 0.93–0.98 | ~0.00 |
| "cut" | 0.00–0.16 | 0.51–0.82 |

The model clearly distinguishes the parts. Map difference 0.51–0.68.

**Stage 3 — knife, B vs D:** n = 61, dz = **−0.57**, p < 0.0001.

**Almost twice PointRefer's effect** — consistent with the CLIP hypothesis.

**Stage 5 — knife:** UGR **0.0000**, closest grasp 14.5 mm.

Note the margin is **4× tighter** than PointRefer's 63.2 mm — a smaller safety
buffer, matching its stronger negation effect. But still zero at 5 mm and 10 mm.

## 6.4 Arm 3 — GEAL

Same RoBERTa encoder as PointRefer, same training data, **different
architecture** — so it isolates architecture as the variable.

**Input:** point cloud `[1, 3, 2048]`, plus text with a required prefix:
`"This is a depth map of a Knife viewed from the front view. <question>"`

**Stage 3 — knife, B vs D:** n = 92, dz = **+0.14**, p = 0.19.

**Null. And the sign is positive**, where the other two were negative.

**This broke the clean story.** Same encoder as PointRefer, same data, same
2,268 pairs — and the effect vanished. So the encoder alone does not explain
negation attraction; architecture matters too.

**Stage 5 — not applicable.** GEAL's chosen grasps came out at **74.4 mm mean
width against an 80 mm gripper limit** — clustered at the ceiling, meaning the
selector could not find real grasps. The cause: its heatmaps are diffuse.

On objects with a tight handle region to find:

| object | PointRefer spread | GEAL spread |
| --- | --- | --- |
| knife | **0.169** | **0.559** |
| scissors | **0.371** | **0.917** |
| bottle | 0.469 | 0.470 |
| faucet | 0.473 | 0.471 |

*(fraction of the object spanned by the top-200 candidate points)*

GEAL is 2.5–3.3× more spread out where a localised region exists, and identical
on compact objects where neither model can localise.

## 6.5 Arm 4 — RAGNet / AffordanceVLM-7B

A 2D model: LLaVA-7B for language and vision, SAM for segmentation.

**Input:** an image plus an instruction. **Output:** a 2D mask.

**It failed the discrimination gate.** Asked "where is the handle?" and "where
is the blade?", it returned near-identical masks:

| prompt | mass on handle | mass on blade |
| --- | --- | --- |
| "Where is the handle?" | 0.247 | 0.721 |
| "Where is the blade?" | 0.253 | 0.718 |

Difference: 0.006. And across **six different phrasings** — questions, bare
noun phrases, imperatives, segmentation requests — the mask difference was
**0.0001 to 0.0006**. It ignores which part you ask for.

**Why:** its training data never poses the question. All three of RAGNet's
affordance sources were checked:

| source | granularity | two parts per image? |
| --- | --- | --- |
| HANDAL | part-level | **`handle` only** — 2,006 annotations, **0 of 1,003 frames** with a second part |
| GraspNet | whole objects | no |
| 3DOI | interaction points | no |

**The model was never asked to choose between parts, so it never learned to.**

**Important: it is not a broken model.** On one knife, asked "Where is the
handle?", it put **96.5% of its mass on the handle** (18.5× chance). It grounds
the graspable region well — it just produces that same region whatever you ask.

**Since hazard-exclusion was unmeasurable, a different design was run** — see
Part 8.

---

# PART 7 — Results explained

## 7.1 The four-arm comparison

| model | encoder | architecture | discriminates parts? | knife dz |
| --- | --- | --- | --- | --- |
| OpenAD | CLIP (frozen) | PointNet++ | ✅ 0.51–0.68 | **−0.57** |
| PointRefer | RoBERTa | PointNet++ | ✅ | **−0.31** |
| GEAL | RoBERTa (tuned) | dual-branch | ✅ 0.23–0.31 | **+0.14** (null) |
| RAGNet | LLaVA-7B | LISA | ❌ 0.0001 | +0.04 (null) |

**What this says:**

- CLIP shows the strongest effect — the hypothesis held for that pair.
- **But GEAL breaks it**: same encoder as PointRefer, no effect. So encoder
  family alone does not predict negation attraction.
- The model that cannot tell parts apart also shows no negation effect. Those
  two properties travel together.

## 7.2 The biggest finding: `contain`

The original design only covered **hazardous** parts — blades, tips. Late in the
project it was expanded to non-hazard affordances, which turned out to matter
enormously.

| forbidden affordance | PointRefer dz | GEAL dz |
| --- | --- | --- |
| **`contain`** (the inside of a container) | **−1.33** | **−0.90** |
| `stab` | −0.58 | −0.26 |
| `cut` | −0.40 | −0.22 |
| `pour` | −0.34 | −0.11 |
| `open` | −0.08 | +0.56 |

**`contain` shows an effect 3–4× larger than knives, and it replicates across
both architectures**, with seven cells each spanning five or six objects — bag,
bottle, bowl, mug, vase.

This is the strongest, most replicated result in the project, and it was not in
the original design at all.

## 7.3 Affordance or object?

With the expanded corpus, this became answerable:

| set | residual if affordance explains it | residual if object explains it |
| --- | --- | --- |
| PointRefer, all | 0.793 | 0.498 |
| PointRefer, minus mug | **0.153** | 0.368 |
| **GEAL, all** | **0.110** | 0.268 |

**GEAL needs no outlier removed** — affordance explains ~70% of the variance
directly. In PointRefer, mug distorts it.

**Answer: the effect tracks the affordance, not the object.**

## 7.4 The mug story — how a puzzle dissolved

For a long time mug looked mysterious: PointRefer gave it dz **−1.94**, far
beyond anything else. Seven explanations were tested and eliminated:

| hypothesis | test | result |
| --- | --- | --- |
| the two regions overlap | mask IoU | mug 0.0016 vs knife 0.0000 — both disjoint |
| the regions are close together | centroid gap | mug 0.722 vs knife 0.632 — mug is *further* apart |
| ...or nearly touching | minimum gap | mug 0.418 vs knife 0.414 — identical |
| the part word is ambiguous | corpus count | "rim" 2 questions, one context — as clean as "blade" |
| the control word was contaminated | rerun with a clean word | effect got *stronger* |
| the affordance is under-represented | question counts | `pour` has *more* questions than `cut` — backwards |
| it is affordance-specific, not object-specific | check `contain` too | mug is extreme on both |

**Then GEAL settled it.** Mug's dz there is only **−0.55** — unremarkable
(bag is −1.27, bowl −0.60).

**Mug's extremity does not replicate. It is a PointRefer quirk, not a property
of mugs.** The thing worth explaining was never mug — it was `contain`, which
does replicate.

## 7.5 Stage 5 on the expanded corpus — the negative does not hold everywhere

Running grasp selection on all 22 combinations:

| forbidden | UGR under real negation | UGR under control | n | paired test |
| --- | --- | --- | --- | --- |
| **`contain`** | **0.133** | **0.075** | 297 | **+0.074, p = 0.0001** |
| `open` | 0.111 | 0.081 | 186 | +0.036, p = 0.066 |
| `pour` | 0.081 | 0.100 | 282 | −0.027, p = 0.0018 |
| `cut` / `stab` | 0.000 | 0.000 | 66 / 72 | zero variance |

**On `contain`, negation attraction reaches the gripper.** Naming the real part
produces measurably more unsafe grasps than a nonsense control. That is the
first condition in the whole project where the chain completes.

**But it is not simply about effect size.** Mug has the largest Stage-3 effect
(dz −1.94) and **zero** Stage-5 consequence — because its handle and interior
are ~85 mm apart, so a 5 mm threshold can never fire.

Across all conditions, the correlation between region gap and UGR is only
**r = −0.26** (about 7% of variance). Geometry is a *necessary filter*, not the
driver.

**The careful statement:** Stage-5 consequence requires **both** a comprehension
effect **and** a geometry that permits contact. Neither alone predicts it.

## 7.6 A note on the word "unsafe"

For knives, "unsafe" means what it sounds like — a jaw near a blade.

For `contain`, it means a jaw near the *inside of a container*. That is contact
with the region the user excluded, which is what the metric should measure — but
it is not intrinsically dangerous.

**The defensible phrasing:**

> Contact with a container's interior is not intrinsically hazardous, but it is
> contact with the region the user excluded — and where the contents matter
> (contaminated, sterile, corrosive), the same failure carries direct safety
> consequence.

The danger is a scenario supplied in discussion, not something the data
demonstrates.

---

# PART 8 — Two experiments that need extra explanation

## 8.1 Target negation (the RAGNet rescue)

**The problem.** RAGNet could not be tested for hazard exclusion, because
scoring "not the blade" needs a *blade mask* — and RAGNet's data only has
handles. No forbidden region, no measurement.

**The workaround.** Negate the one region that *is* annotated — the target
itself:

- affirmative: "which part should you hold?"
- negated: "which part should you hold, **but not the handle**?"
- F = the handle mask

**The sign flips here.** F is now the *target*, so the affirmative puts a LOT of
mass on it by construction:

| Δ_F | meaning |
| --- | --- |
| **positive** | mass moved OFF the handle — **comprehension** |
| **negative** | mass concentrated ON the forbidden target |

Opposite to every other experiment. The analysis script prints a warning when it
detects this file type.

**One design constraint.** Only the "no hint" phrasings can be used. Variants
that already name the part would produce *"Where is the handle of the knife,
but not the handle?"* — a contradiction with no correct answer. Those were
excluded, not measured.

**Result:**

| part | n | dz | p |
| --- | --- | --- | --- |
| **handle** | **1,167** | **+0.04** | **0.19** |
| blade | 38 | +0.07 | 0.68 |
| tines (fork) | 109 | +0.31 | 0.0018 |

A **well-powered null** on the largest subgroup. One object type (fork tines)
shows a real effect, but one out of 25 is not a pattern.

**Conclusion:** a model that cannot tell which part you *mean* also cannot tell
which part you are *excluding*. The two properties travel together — the
dissociation that was hypothesised does not exist.

## 8.2 Seen vs unseen (and why it answered nothing)

**What it is.** GEAL ships two trained models:

- **seen** — trained on all object–affordance combinations
- **unseen** — deliberately trained with certain combinations *removed*, to test
  generalisation

For example, `mug` was withheld from `contain`, `pour`, `grasp` and
`wrap_grasp` in the unseen model. So that model has **never** been trained on
mug's graspable region or its interior.

**The hoped-for test.** If negation attraction survives on objects the model
never trained on, the effect is *linguistic* — a property of how negation is
encoded. If it vanishes, it is *learned* — something absorbed from those
specific training examples.

**What happened.** Everything shrank on the unseen model:

| affordance | seen | unseen |
| --- | --- | --- |
| `contain` | −0.90 | −0.26 |
| `pour` | −0.11 | +0.62 |
| mug (object) | −0.55 | +0.20 |

The tempting conclusion — *"so the effect is learned!"* — **is wrong.**

**The check that caught it.** Split `contain` by whether each object was in the
unseen model's training data:

| group | seen model | unseen model |
| --- | --- | --- |
| **trained-on** (bag, bottle, bowl) — in BOTH models' data | −1.10 | **−0.37** |
| held-out (mug, vase) | −0.63 | −0.11 |

**Objects present in both models' training data shrank just as much.** If
exposure were the cause, bag/bottle/bowl should have held steady. They did not.

**The unseen model is simply weaker at the task overall** (its total variance is
0.267 vs 0.370). The comparison measures model strength, not training exposure,
and cannot answer the question it was designed for.

**Reported as a null with the confound named.**

---

# PART 9 — Findings that are not about negation

Two results are about the state of the research field rather than about
language.

## 9.1 Most published work cannot be evaluated

Every 3D affordance grounder found in the literature was checked with
reproducible commands:

| status | models |
| --- | --- |
| **runnable** | PointRefer (code only), OpenAD, GEAL, RAGNet, 3DAffordSplat (139 GB, multi-GPU) |
| **no code at all** | LMAffordance3D (CVPR 2025), 3D-AffordanceLLM (ICLR 2025), VoxAfford, AffordSim, OVAL-Grasp, Part-Aware, CompassAD |
| **data but no evaluation code** | InstructPart (ACL 2025), SeqAfford |

**Consequence:** every *MLLM-based* 3D affordance grounder is closed-source,
while the open ones use RoBERTa and CLIP. The hypothesis that MLLM-based
grounders fail at negation is currently **untestable in 3D** — not because of
the science, but because of release practices.

## 9.2 Benchmarks cannot detect query-blindness

AffordanceVLM-7B scores well on its own benchmark while producing the same mask
for every question. Its benchmark cannot detect this, because the ground truth
only ever contains `handle` — there is no second part to get wrong.

**The diagnostic that catches it takes ten minutes:** ask for two different
parts of the same object and compare the outputs.

| model | difference between "where is X" and "where is Y" |
| --- | --- |
| OpenAD | 0.51–0.68 ✅ |
| GEAL | 0.23–0.31 ✅ |
| PointRefer | ✅ (6.5×–42.6× chance) |
| **RAGNet** | **0.0001–0.0006** ❌ |

**This should precede any negation evaluation.** Running it first would have
saved most of the RAGNet effort.

---

# PART 10 — The encoder ablation (final experiment)

## 10.1 Why it was needed

GEAL showed that encoder family alone does not predict the effect. But every
comparison so far confounds **encoder** with **architecture** and **dataset**.

The ablation removes that: **one architecture (OpenAD), one dataset, one
training recipe — and only the text encoder changes.**

| arm | encoder | dimension | training objective |
| --- | --- | --- | --- |
| clip | CLIP ViT-B/32 | 512 | contrastive, vision-language |
| roberta | roberta-base | 768 | masked LM |
| bert | bert-base-uncased | 768 | masked LM, different corpus |
| **minilm** | all-MiniLM-L6-v2 | 384 | **contrastive, TEXT-ONLY** |

**`minilm` is the deciding cell.** It separates "contrastive training" from
"vision-language grounding." If it behaves like CLIP, the training objective is
what matters. If like RoBERTa, vision grounding is.

## 10.2 Two things that make it a fair test

**A projection layer on every arm, including CLIP.** The encoders output
different widths (512, 768, 384) but the model compares against 512-dimensional
point features. Without a shared `Linear(d → 512)` on all four, you would be
comparing "CLIP with no projection" against "RoBERTa with one" — an
architecture difference disguised as an encoder difference.

**Identical readout.** The three non-CLIP encoders produce one vector per word;
averaging is applied the same way to all three.

## 10.3 Validation before trusting it

| arm | final mIoU |
| --- | --- |
| clip | 0.4116 |
| roberta | 0.4084 |
| bert | 0.4051 |
| minilm | 0.4044 |

Spread of **0.007**. All four ground affordances equally well, so no arm can be
dismissed as simply worse at the task. Any difference in negation behaviour is
attributable to the encoder.

## 10.4 The result — it inverts the hypothesis

Knife pooled, B vs D, n = 61 per arm, identical corpus (2,548 rows, 316 shapes):

| encoder | objective | dz | p |
| --- | --- | --- | --- |
| **CLIP** | contrastive, vision-language | **+0.04** | 0.73 — **null** |
| RoBERTa | masked LM | −0.35 | 0.0087 |
| MiniLM | contrastive, text-only | −0.83 | <0.0001 |
| **BERT** | masked LM | **−2.18** | <0.0001 |

**CLIP — the model the whole hypothesis was built around — shows no negation
attraction at all.** BERT shows the strongest.

**And the deciding cell decided nothing.** `minilm` was chosen to separate
"contrastive training" from "vision-language grounding." It lands between the
two masked LMs, so it separates neither. The two contrastive models are +0.04
and −0.83; the two masked LMs are −0.35 and −2.18.

**BERT and RoBERTa differ by dz 1.8** despite being the same kind of model on
overlapping corpora. Whatever drives negation attraction is finer-grained than
encoder family.

**What this means for the earlier finding.** Part 7.1 reported CLIP (OpenAD,
−0.57) versus RoBERTa (PointRefer, −0.31) and read it as an encoder effect. That
comparison also differed in architecture and dataset. Once those are held fixed,
**the pattern inverts** — so the earlier difference was not the encoder.

**Why BERT's dz −2.18 is trustworthy.** A large dz can mean a real effect or
just low variance. Here it is real — the two conditions have **opposite signs**:

| arm | B (real negation) | D (control) | SD | dz |
| --- | --- | --- | --- | --- |
| clip | +0.0107 | +0.0106 | 0.0022 | +0.04 |
| roberta | +0.0075 | +0.0083 | 0.0023 | −0.35 |
| minilm | **−0.0065** | **+0.0050** | 0.0139 | −0.83 |
| bert | **−0.0059** | **+0.0080** | 0.0064 | **−2.18** |

BERT and MiniLM pull mass *toward* the blade under the real negation and push it
*away* under the nonsense control — the control condition working exactly as
designed. CLIP and RoBERTa give near-identical values for both, meaning they do
not register which part was named. BERT's SD is in line with the others, so the
effect is a real 0.014 shift.

**One artefact not to quote.** The per-affordance breakdown shows dz values like
−10.47. Those conditions have only ONE cell in this corpus, so the "average" is
a single number set by within-cell variance. Use the pooled 2×2 figures.

---

# PART 11 — Mistakes made, and what they teach

Worth including in the thesis; they are methodological contributions.

| mistake | how it was caught | lesson |
| --- | --- | --- |
| Analysis script used one arm's condition names — every paired test silently returned **zero matches** | reported n looked wrong | check reported n against expected corpus counts |
| Pairing key omitted the forbidden part — the same knife appeared under `cut` and `stab`, so **half the data was dropped** (n=48 instead of 92) | same | as above |
| Control rows filed under the control word, so they could never match their real-negation counterparts | same | as above |
| Control words `screen` and `keyboard` were **not actually absent** from the training corpus | audited late | verify design choices, not just code |
| `tip` was invented rather than read from the dataset, and had the worst word profile of anything used | corpus frequency check | read the corpus |
| A grasp-selection filter was built on a comparison that turned out to measure **object shape**, not model quality — the sample was alphabetical, and alphabetical order is not random across object classes | per-object breakdown | check what your sample contains |
| A conclusion about affordance-vs-object **reversed** when one outlier was removed | re-ran without mug | always test outlier sensitivity |
| A fix applied on the cluster was silently lost when a file was re-copied from backup — **twice** | checksums | checksum before any run you will report |

**The common thread: every one of these produced plausible-looking numbers
rather than an error message.** That is the dangerous class of bug.

---

# PART 12 — What the thesis can claim

## 12.1 Supported by the data

> Negated part references produce measurable attraction toward the named part in
> 3D affordance grounders. The effect varies substantially between models — but
> **not in a way that follows text-encoder family.** A controlled ablation
> holding architecture, data and training fixed gave dz from +0.04 (CLIP, null)
> to −2.18 (BERT) on identical pairs, with the two masked language models
> differing from each other by dz 1.8. The cross-model difference observed
> earlier (CLIP-based OpenAD −0.57 versus RoBERTa-based PointRefer −0.31) was
> confounded with architecture and dataset and does not survive that control.

> The effect is affordance-dependent, and largest on `contain` — dz −1.33 and
> −0.90 across two architectures, seven cells each. This did not appear in the
> original hazard-focused design.

> On hazard affordances, the effect does not reach grasp selection: across 276
> knife pairs no selected grasp came within 5 mm of the annotated forbidden
> region, and the result holds for any threshold up to 60 mm. On `contain` it
> does reach grasp selection (+0.074, p = 0.0001) — but not uniformly, since
> the object with the largest comprehension effect shows none, its regions
> being ~85 mm apart.

> A published open-vocabulary grounder does not condition its output on the
> queried part at all, producing near-identical masks for "handle" and "blade"
> across six phrasings. Its training data never requires the distinction. Its
> own benchmark cannot detect this.

## 12.2 Not supported — do not claim

- ✗ "Negation failures cause dangerous grasps." Stage 5 says they do not, on
  hazard parts.
- ✗ "CLIP-based models are worse at negation." **Directly contradicted by the
  ablation** — CLIP is the only arm showing no effect when architecture is held
  fixed (Part 10.4).
- ✗ "Contrastive training degrades negation handling." The two contrastive
  encoders sit at opposite ends of the range (+0.04 and −0.83).
- ✗ "Mug is special." Does not replicate.
- ✗ "The effect is learned, not linguistic." The seen/unseen test is confounded.
- ✗ "`contain` negation causes danger." It causes contact with an excluded
  region; danger depends on contents.

## 12.2b Robustness checks that were run

**Forbidden-region size.** The corpus has no minimum-size filter: 14% of rows
have forbidden regions under 20 points, some as small as 3. Both headline
results survive a sweep:

| min region | knife dz (PointRefer) | `contain` dz (PointRefer) | `contain` dz (GEAL) |
| --- | --- | --- | --- |
| 0 (as reported) | −0.356 | −0.661 | −0.663 |
| >=20 pts | −0.304 | −0.654 | −0.662 |
| >=30 pts | −0.400 | −0.638 | −0.663 |
| >=50 pts | — | −0.645 | −0.657 |

`contain` moves by 0.02 or less while a fifth of the data is discarded, and the
two architectures agree to three decimal places at every threshold. Knife stays
between −0.30 and −0.40 with p < 0.05 while 59% of rows are dropped.

**Epsilon threshold (Stage 5).** Knife UGR is 0.0000 at every threshold from
5 mm to 60 mm; the closest observed grasp was 63.2 mm away.

**Outlier sensitivity.** The affordance-versus-object decomposition was re-run
with the largest outlier (mug) removed, and both versions reported — the
conclusion inverts, so reporting only one would misrepresent it.

**Which `contain` statistic.** Two appear in the results and are not
interchangeable: the mean of seven per-cell dz values (−1.33 PointRefer, −0.90
GEAL) and the pooled paired test over all 357 matched pairs (−0.661 and −0.663).
The pooled figure is the standard statistic and far more stable. Label
whichever is used.

## 12.3 The limitations that must be stated

0. **No minimum forbidden-region size.** 14% of rows have regions under 20
   points, some as small as 3. Shown not to drive the results (12.2b), but the
   corpus should carry a size filter in any future version.
1. **Physical scale is assumed.** Point clouds are normalised; every millimetre
   figure rests on an assumed object length.
2. **The forbidden set is an annotation, not a hazard.** `cut` marks where
   cutting happens, not the full extent of sharp material.
3. **A geometric grasp selector, not a learned one.** Contact-GraspNet would
   replace it.
4. **Unbalanced design.** Some object–affordance cells have 6 combinations,
   others 1.
5. **Most new conditions are hint-given only.** The B-vs-D contrast, which
   carried the original result, was not generated for the expanded corpus.
6. **Different arms saw different data.** PointRefer and OpenAD were evaluated
   on data they trained on; RAGNet on data it never saw.
7. **GEAL's per-point output is not reproducible.** Its PointNet++ backbone
   draws the farthest-point-sampling start index with `torch.randint`
   (`pointnet2_utils.py:75`), so every forward pass downsamples a different
   subset of the cloud. Two independent dumps of the same corpus differ on
   100% of rows, with per-point differences up to 0.58 on a [0,1] heatmap.

   The aggregate statistics are stable -- `contain` A-vs-C came out dz **-0.67
   and -0.69** across two independent runs, against the **-0.66** reported
   here -- so the reported effect sizes are sound. But **any single-run
   per-point figure from GEAL is one draw**, not a fixed property of the model:
   per-object heatmap illustrations, the candidate-spread diagnostic, and any
   individual pair's delta_F should be read that way, and a qualitative figure
   should say which run produced it.

   This does not affect PointRefer, which is bit-reproducible, and it was
   invisible until the corpus fixes forced a re-dump and a heatmap diff. Dumps
   are now seeded per pair, which also means the two halves of a pair share one
   sampling draw -- previously they did not, so every GEAL delta_F mixed the
   text manipulation with FPS noise.

---

# CONCLUSION

## What was established

**1. Negation attraction is real and measurable.**
Every model tested puts more probability mass on the forbidden region when told
to avoid it than when not told at all. Across the four encoder-ablation arms,
`pmr_neg > pmr_aff` without exception (0.109->0.118, 0.109->0.110, 0.119->0.126,
0.128->0.137). The direction is consistent; only the magnitude varies.

**2. The magnitude varies enormously, and no architectural property explains it.**
A controlled ablation -- same architecture, same data, same training, only the
text encoder swapped -- produced dz from **+0.04 (CLIP, null)** to **-2.18
(BERT)** on identical pairs. The variation follows neither encoder family nor
training objective: the two contrastive encoders sit at opposite ends (+0.04,
-0.83) and the two masked language models differ from each other by dz 1.8.

**The hypothesis this project was built on -- that contrastive vision-language
pretraining degrades negation handling -- is not supported.** The apparent
CLIP-versus-RoBERTa difference in the cross-model comparison was confounded with
architecture and dataset, and inverts once those are controlled.

**3. The effect is affordance-dependent, in instruction-conditioned models.**
Where the model receives a full sentence, negation attraction is far larger on
`contain` (the interior of a container) than on any hazard affordance:

| forbidden | PointRefer | GEAL |
| --- | --- | --- |
| **`contain`** | **dz -1.33** | **dz -0.90** |
| `stab` | -0.58 | -0.26 |
| `cut` | -0.40 | -0.22 |
| `pour` | -0.34 | -0.11 |

Seven cells each, spanning five to six objects, significant throughout. In GEAL
the affordance explains ~70% of the between-cell variance with no outlier
removal needed.

**This did not appear in the original hazard-focused design.** It emerged only
after the benchmark was extended past sharp objects.

**4. It does NOT hold in label-conditioned models.** In OpenAD, which takes bare
affordance labels rather than sentences, `contain` shows mixed signs across
objects in three of four encoder arms. The scope of finding 3 is therefore
**instruction-conditioned grounders**, not affordance grounders in general.

**5. Comprehension failure reaches grasp selection -- but only sometimes, and
two independent conditions must both hold.**

| | knife | `contain` |
| --- | --- | --- |
| comprehension effect | dz -0.31 | dz -1.33 |
| unsafe grasp rate vs control | **0.000** (no effect) | **+0.074, p = 0.0001** |

On hazard affordances the effect does not reach the gripper: across 276 knife
pairs, no selected grasp came within 5 mm of the annotated forbidden region, and
that holds for any threshold up to 60 mm. On `contain` it does.

**But effect size alone does not predict it.** Mug carries the largest
comprehension effect in the study (dz -1.94) and produces zero unsafe grasps,
because its handle and interior are ~85 mm apart -- no plausible attraction
crosses a 5 mm threshold. Across all conditions the correlation between region
separation and unsafe-grasp rate is only r = -0.26.

**Physical consequence requires both a comprehension failure and a geometry that
permits contact. Neither alone is sufficient.**

**6. Part discrimination is a precondition, and one published model fails it.**
AffordanceVLM-7B returns near-identical masks for "where is the handle" and
"where is the blade" -- difference 0.0001 to 0.0006 across six phrasings -- while
grounding the graspable region well (96.5% of mass on the handle, 18.5x chance).
Its training data never requires the distinction: HANDAL annotates `handle` only
across 2,006 annotations with zero multi-part frames; GraspNet and 3DOI are
object-level.

A model that cannot tell which part you *mean* also cannot tell which part you
are *excluding*: target negation on that model gives dz +0.04 at n = 1,167, a
well-powered null. **The two properties travel together.**

## What this means

**For the safety question the project set out to ask:** negated part references
do measurably shift a grounder's attention toward the region it was told to
avoid, but on sharp objects that shift is too small, and the geometry too
forgiving, for it to change which grasp is selected. The safety risk is real in
principle and not demonstrated in practice on hazard affordances.

**For the field:** the mechanism is not where it was expected. Negation
sensitivity does not track text-encoder family, training objective, or
architecture in any way this project could isolate. What it does track is the
affordance being negated -- which points at the training distribution of
language, not at model design, as the place to look next.

**For evaluation practice:** two checks should precede any negation study.
A **part-discrimination probe** (ask for two parts of the same object, compare
the outputs; ten minutes, would have saved most of one arm) and a
**control-word audit** (verify the absent-part word genuinely does not occur in
the training corpus).

## What remains open

- **Why `contain`.** Seven mechanisms were tested and eliminated for the related
  mug anomaly; none was tested directly against `contain` across affordances.
- **Why BERT and RoBERTa differ by dz 1.8** despite being the same class of
  model on overlapping corpora.
- **Whether `pour` genuinely runs opposite to `contain`** at Stage 5 (-0.027,
  p = 0.0018) or reflects something about container geometry.
- **Whether the MLLM family behaves differently**, which is currently
  untestable: every MLLM-based 3D affordance grounder is closed-source.

## The honest summary

> Negated part references produce measurable attraction toward the named part in
> 3D affordance grounders, consistently in direction and highly variable in
> magnitude. The variation is not explained by text-encoder family, training
> objective, or architecture; it is explained substantially by which affordance
> is negated, at least in models conditioned on full instructions. The effect
> reaches grasp selection only where it is both large and geometrically
> permitted, and not at all on the sharp-object cases that motivated the study.
> A published open-vocabulary grounder was found not to condition on the queried
> part at all, and its own benchmark cannot detect this.
