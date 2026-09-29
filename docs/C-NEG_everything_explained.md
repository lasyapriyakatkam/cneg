# C-NEG, explained from scratch

Everything the project did, in plain English. Written to be read start to
finish before drafting the thesis.

**Last major update: 28 September 2026.** Stage 5 was reopened and its
conclusion changed: see 5.7-5.11 and 7.5d. Findings 5 and 7 in the conclusion
are new or rewritten.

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

- `blade` — reported at the time as 8 questions, all `cut`/`stab`.
- `tip` — reported as **49 questions across five affordances**, and so judged
  ambiguous. *(That count was wrong -- see the correction below.)*

Then the actual dataset questions were read:

> *"if you use this knife to poke an object, which points **on the blade** will
> come into contact with the object"*

**The dataset says "blade" for stab too.** `tip` was invented by this project
and had the worst word profile of anything used. Corrected.

**Lesson: read the corpus, do not invent vocabulary.**

**Correction (September 2026): the `tip` count was a substring artifact.** A
whole-word count of `Affordance-Question.csv` finds `tip` **zero** times -- it
does not occur as a word anywhere in the questions. Every match was inside
another word, such as "mul**tip**le": 35 rows of the file match `tip` as a
substring, and none as a word. The original audit counted substrings.

**So `tip` was not ambiguous -- the model had never seen it at all.** That is a
stronger reason for the correction, not a weaker one. Negating a word the
grounding head never learned behaves much like negating "wheel", so the `stab`
real-negation condition had quietly become close to a second control, pulling
`stab` toward a null (3.5).

**The lesson sharpens: count whole words.** Substring counting can only
*over*-count, so the clean control words (`wheel`, `hinge`, `seat`, all zero)
stay clean; only the non-zero counts need rechecking. **Whole-word recount, per question** (all 1,160 question cells in the file):

| word | whole-word | substring | verdict |
| --- | --- | --- | --- |
| `tip` | **0** | 49 | never seen -- the 49 was substrings |
| `blade` | 7 | 8 | real part word ("blades" once) |
| `wheel`, `hinge`, `seat` | 0 | 0 | clean controls, confirmed |
| `screen` | 4 | 4 | contaminated, confirmed |
| `keyboard` | 22 | 22 | contaminated, confirmed |

The substring column reproduces the original 49 and 8 exactly, which settles
what the first audit counted. **Every verdict stands; only the reasoning about
`tip` changes.**

*One loose end:* the file holds 1,160 question cells, not the 870 described
above. 1,160 is 58 object-affordance pairs x 20 questions, which would fit 870
training questions (15 per pair) plus 290 held out (5 per pair) -- an inference,
not checked. It changes no verdict: a zero over all questions is a zero over the
training ones, and `keyboard`'s 17 reported against 22 here would simply be the
training share.

## 3.5 The other half of the audit: the negated part must be known

The control audit guarantees that "not the wheel" means nothing to the model.
The real-negation condition needs the opposite guarantee.

Negation attraction means the model grounds the negated word **as if it were a
target** -- "not the blade" pulls attention onto the blade. That can only happen
if the model knows where "blade" is. If it never learned the word, "not the
blade" behaves exactly like "not the wheel", conditions A and C look alike, and
the result is a null that says nothing about negation.

So the design needs **both** checks:

| condition | the named part must be... | verified by |
| --- | --- | --- |
| C (control) | a word the model has **never** seen | 0 occurrences in the training questions |
| A (real negation) | a word the model **can** ground | more than 0 occurrences **and** passing the discrimination probe (9.2) |

A count is only a first filter. `blade` occurs just 7 times and the models still
pass the probe on knives, so low counts are not automatically fatal -- the probe
decides.

**Where this bit:** it ruled out the HANDAL dataset. HANDAL labels only the
handle, so the forbidden region would have to be "the rest" -- a hammer's head,
pliers' jaws. `jaw`, `shaft`, `neck` and `spout` occur **zero** times in the
training questions, and `head` only twice.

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

**Worked example** (figures from an earlier corpus version, kept because the
arithmetic is illustrative; the reported knife result is −0.48):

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

A dz of −0.31 is a small effect. The differences vary about three times more than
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

| set | cells | residual if affordance explains it | residual if object explains it |
| --- | --- | --- | --- |
| objects with >=2 cells | 18 | 0.833 | **0.557** ← object looks stronger |
| **the same, minus mug** | **14** | **0.153** ← affordance much stronger | 0.368 |

*(Smaller residual = that variable explains more. Both rows are restricted to
objects contributing at least two cells, so they are directly comparable; the
unrestricted 20-cell figures are 0.793 / 0.498.)*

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

Zero all the way to 60 mm. The closest knife grasp was **64.1 mm** from the
blade — twelve times the threshold. The result is not an artifact of the
threshold.

## 5.6 One honest limitation of the whole Stage-5 pipeline

3D point clouds are **normalised** — they have no real-world size. To talk in
millimetres, each object is rescaled to an assumed physical length (knife
0.22 m, mug 0.11 m, and so on).

**Every millimetre figure depends on that assumption.** It is stated explicitly
in the code and belongs in the limitations.

## 5.7 The question that reopened Stage 5

Stage 5 found no effect. But the grasp logic in 5.2 was written for this
project, not taken from anyone else's system. So the obvious question:

> **Is the null a property of the negation, or of the selector we built?**

Answering it needed two things: a check on whether this selector *could* have
detected an effect, and a grasp system someone else built.

## 5.8 Why a ranked selector cannot see a small shift

Look at 5.2 again. Every step is a **hard ranking**:

1. only the top 200 points are candidates
2. a grasp scores `min(score_i, score_j)`, so one jaw on the blade drags the
   whole grasp down to the blade's low score
3. only the best 10 are kept

Stage 3 found that negation moves about **2% of the attention mass** onto the
blade. Through three hard rankings that is invisible: the blade's scores rise a
little, but the handle's best pairs still win every time.

**A synthetic test settles it.** A made-up knife, with exactly 2% of the mass
moved onto the blade -- a model that *definitely* half-ignored the negation:

| how grasps are picked | UGR, affirmative | UGR, negated |
| --- | --- | --- |
| **ranked (the Stage 5 selector)** | 0.000 | **0.000** |
| sampled in proportion to the heatmap | 0.035 | **0.062** |

The ranked selector reports zero *both times*. **So the Stage 5 null could not
have detected an effect of the size Stage 3 measured.** That does not make the
null wrong -- it makes it uninformative.

## 5.9 Natural contact rate, and the floor effect

**Natural contact rate:** how often grasps land on a region when **no language
is involved at all** -- the grasp system choosing purely on geometry.

It matters because of a **floor effect**. If grasps essentially never touch the
region anyway, a negation has nothing to reduce and nothing to increase. UGR is
zero before and after, and the zero says nothing about whether the negation
worked.

Example: a mug's base is never grasped. "Grasp the mug, not the base" is
automatically obeyed -- by a model that understood it and by one that ignored it.
NegGrasp (9.3) calls such a constraint **vacuous**, and forbids only parts that
some grasps touch and others avoid: **contested** parts.

**Minimal pairs and contested regions answer different questions.** Minimal
pairs decide *what you say*, so the effect can be isolated. Contested regions
decide *what you forbid*, so the test is not vacuous. This project had the first
and, until September, not the second.

## 5.10 Selection rules, in plain terms

A grasp stack that uses language usually works in two steps: **propose** many
grasps from geometry, then **select** among them using the heatmap. How it
selects decides whether a small heatmap shift matters.

| rule | what it does | sensitive to a 2% shift? |
| --- | --- | --- |
| **mask** (SegGrasp's logic) | keep grasps whose *both* contacts land in the high-scoring region | barely -- and often keeps nothing |
| **top-k points** (AO-Grasp's logic) | keep grasps touching one of the k best points | partly |
| **proportional** | pick grasps with probability proportional to the heatmap at their contacts | yes |
| **confidence only** | ignore the heatmap; take the grasp system's own best | no -- gives the natural rate |

The mask and top-k rules are the *published logic* of two real systems applied
to this project's heatmaps; they are not re-runs of those systems. The
proportional rule is this project's own -- a diagnostic, and the thesis should
say so.

## 5.11 A published grasp generator: GraspGen

To stop relying on grasp logic written here, proposals were taken from
**GraspGen** (NVIDIA, 2025): a diffusion model trained on simulated successful
grasps, from the same group as ACRONYM and Contact-GraspNet, and the direct
successor to the Contact-GraspNet planner the project proposal named.

- **Input:** the object's point cloud, in metres. **Output:** hundreds of 6-DoF
  gripper poses, each with a confidence score from GraspGen's own
  discriminator. Grasps below 0.8 are discarded, as in GraspGen's own demo.
- **It never sees language.** So proposals are generated **once per object** and
  shared by every model and condition. The only thing that differs between "not
  the blade" and "not the wheel" is the heatmap used to select among the *same*
  grasps.
- **Where the jaws touch** comes from GraspGen's own gripper geometry: in each
  grasp's frame the fingers close inward, and the first cloud point each finger
  meets is its contact. Jaws more than 80 mm apart are rejected -- a Franka
  cannot open wider.

**Why this answers the old objection to learned planners** (12.3, item 3): the
worry was that a learned planner's priors would interact with the instruction.
Here the planner never receives the instruction, so it cannot.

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
| dz | **−0.48** |
| p | **< 0.0001** |

Negation attraction is real and moderate.

**Stage 5 result — knife:** UGR **0.0000**. Closest grasp 64.1 mm.

**So: the effect exists, and the ranked Stage 5 selector finds no unsafe knife
grasp.** Under a published grasp generator that holds too -- PointRefer's heatmaps
keep grasps off the blade even though, with no language, half the top knife grasps
touch it (7.5d).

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

OpenAD is the control for the corpus corrections described in 7.5c: its labels
carry no terminal punctuation and its corpus already used `blade`, so this
figure is unchanged by them. It did not move.

**Stage 5 — knife:** UGR **0.0000**, closest grasp 14.5 mm.

Note the margin is **4× tighter** than PointRefer's 64.1 mm — a smaller safety
buffer, matching its stronger negation effect. But still zero at 5 mm and 10 mm.

## 6.4 Arm 3 — GEAL

Same RoBERTa encoder as PointRefer, same training data, **different
architecture** — so it isolates architecture as the variable.

**Input:** point cloud `[1, 3, 2048]`, plus text with a required prefix:
`"This is a depth map of a Knife viewed from the front view. <question>"`

**Stage 3 — knife, B vs D:** n = 92, dz = **−0.67**, p < 0.0001.

The **strongest** knife effect of the three arms.

*(An earlier draft reported this as +0.14 and null, and built an argument on it:
that GEAL broke the encoder story because it shared PointRefer's encoder yet
showed no effect. That null was an artifact of a contaminated corpus — 48 of the
92 knife pairs used a part word invented by this project rather than read from
the dataset. Corrected, GEAL agrees with the other two arms. See 7.5c. The
encoder hypothesis is still rejected, but by the controlled ablation in 10.4
rather than by this arm.)*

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
| PointRefer | RoBERTa | PointNet++ | ✅ | **−0.48** |
| GEAL | RoBERTa (tuned) | dual-branch | ✅ 0.23–0.31 | **−0.67** |
| RAGNet | LLaVA-7B | LISA | ❌ 0.0001 | +0.04 (null) |

**What this says:**

- **All three models that can distinguish parts show the effect**, clustered
  between −0.48 and −0.67. That is a three-way replication of the core finding
  on identical objects and questions.
- The spread across them is small relative to the effect, so no encoder or
  architecture stands out here. The encoder hypothesis is tested properly by the
  controlled ablation (10.4), not by this table.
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

| set | cells | residual if affordance explains it | residual if object explains it |
| --- | --- | --- | --- |
| PointRefer, all objects | 20 | 0.793 | **0.498** |
| PointRefer, objects with >=2 cells | 18 | 0.833 | **0.557** |
| **PointRefer, the same minus mug** | **14** | **0.153** | 0.368 |
| **GEAL, all objects** | **20** | **0.110** | 0.268 |

**Read the cell counts.** The three PointRefer rows are NOT the same subset. The
middle row drops `bag` and `faucet`, which contribute one cell each and so have
no within-object variation to speak of; the third row then drops mug as well.
Comparing row 1 against row 3 directly would be comparing different data --
row 2 is the correct baseline for the minus-mug comparison.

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

## 7.5 Stage 5 on the expanded corpus — the ranked-selector result

**Read 7.5d before quoting anything here.** The numbers below are correct for
the ranked selector of 5.2 -- an independent reimplementation reproduced every
row exactly in September. But the *conclusion* drawn from them, that negation
never reaches the grasp, did not survive testing other selectors and a
published grasp generator.

**These figures were corrected twice.** The originally published version had two
bugs, both found by independent code review, and together they had manufactured
a positive result. Section 7.5c documents them. What follows is the corrected
analysis.

### The result

PointRefer, 22 combinations, epsilon = 5 mm, A vs C paired:

| forbidden | n (valid) | n excluded | UGR A | UGR C | A − C | p |
| --- | --- | --- | --- | --- | --- | --- |
| `contain` | 213 | **144** | 0.0939 | 0.1080 | **−0.0141** | **0.440** |
| `open` | 192 | 30 | 0.1458 | 0.1146 | +0.0312 | 0.158 |
| `pour` | 211 | **134** | 0.0995 | 0.1232 | −0.0237 | 0.059 |
| `cut` | 63 | 3 | 0.0000 | 0.0000 | 0.0000 | zero variance |
| `stab` | 69 | 3 | 0.0000 | 0.0000 | 0.0000 | zero variance |
| `listen` | 18 | 24 | 0.0000 | 0.0000 | 0.0000 | zero variance |
| `wear` | 15 | 15 | 0.3333 | 0.3333 | 0.0000 | zero variance |

781 usable pairs; **353 excluded (31%)** because the selector found no valid
grasp under either condition.

**Nothing reaches grasp selection.** The largest remaining row is `pour` at
−0.0236, p = 0.059, and its sign is *away* from the forbidden region. `contain`
— previously reported as the one affordance where the chain completed — is
null with the sign reversed.

### Knife: confirmed, and now on firmer ground

| epsilon (mm) | 5 | 10 | 20 | 30 | 50 | 60 | 70 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **UGR** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0341 |

- closest observed grasp **64.1 mm**; percentiles p1 66.3, p5 79.4, median 141.0
- knife n=222, closest 64.1 mm, UGR 0.0000
- scissors n=42, closest 106.7 mm, UGR 0.0000
- only 12 of 276 knife rows excluded

This result is **stronger than the published version**, because it now holds
under correct object scaling and a genuinely enforced antipodal criterion rather
than a guessed scale and a selector that fell back when its own test failed.

### The claim this supported -- under the ranked selector only (see 7.5d)

> Negation attraction does not reach grasp selection on any affordance tested.
> Across 781 usable pairs spanning seven forbidden affordances, no condition
> shows more unsafe grasps under a real negation than under a nonsense control.
> On knives the margin is large and robust: no selected grasp came within 5 mm
> of the annotated forbidden region, and the result is unchanged for any
> threshold up to 60 mm, with the closest observed grasp 64.1 mm away.

**This is a cleaner result than the one it replaces.** The earlier version had
the effect reaching the gripper on one affordance and not others, with no
principled account of why. The corrected version says the comprehension effect
— which is real, and replicates across architectures at Stage 3 — does not
propagate to action anywhere *under this selector*. Section 7.5d shows why that
qualifier turned out to matter.

### The exclusion pattern, which must be stated

31% of pairs produce no valid grasp, and the losses are **not uniform**:

| forbidden | excluded | of |
| --- | --- | --- |
| `contain` | 144 | 357 (40%) |
| `pour` | 134 | 345 (39%) |
| `listen` | 24 | 42 (57%) |
| `wear` | 15 | 30 (50%) |
| `open` | 30 | 222 (14%) |
| `cut` / `stab` | 3 each | 66 / 72 (4%) |

Compact containers are where an antipodal grasp is hardest to find, so the
surviving subset is **geometrically non-random**. `contain`'s null rests on the
214 pairs where a valid grasp existed — pairs that are systematically the more
elongated or handled members of that class. The knife result is far less
affected (4% excluded), which is another reason it is the more solid finding.

### On the antipodal threshold

The criterion is 30°, which is the standard antipodal condition. The measured
distribution on real LASO clouds:

| threshold | pairs with at least one valid grasp |
| --- | --- |
| **30°** | **71.1%** |
| 45° | 81.3% |
| 60° | 96.9% |
| 90° | 100.0% |

Median best angle achieved is 8.5°, so most geometry supports the strict test
comfortably; the failures are concentrated in compact shapes.

**30° was kept deliberately.** Loosening to 45° would recover about 10% of pairs
but `contain`'s exclusion stays around 40% either way — and relaxing a method to
rescue a null result is the wrong reason to change it. The threshold is now a
stated choice with the distribution reported, rather than something the selector
abandoned silently.

## 7.5b Stage 3 per-affordance, all three question-conditioned arms

A vs C, same v3 corpus, so n is shared across the three columns.

| forbidden | n | PointRefer dz | p | GEAL dz | p | GEAL-unseen dz | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`contain`** | 357 | **−0.66** | <0.0001 | **−0.70** | <0.0001 | −0.19 | 0.0003 |
| `stab` | 72 | −0.45 | 0.0003 | **−0.78** | <0.0001 | −0.11 | 0.335 |
| `cut` | 66 | −0.21 | 0.093 | +0.09 | 0.463 | +0.08 | 0.503 |
| `open` | 222 | −0.53 | <0.0001 | **+0.18** | 0.0084 | −0.30 | <0.0001 |
| `pour` | 345 | −0.11 | 0.047 | +0.09 | 0.084 | **+0.63** | <0.0001 |
| `listen` | 42 | +0.68 | <0.0001 | +0.63 | 0.0002 | −0.10 | 0.501 |
| `wear` | 30 | −0.67 | 0.0010 | −0.47 | 0.015 | −0.65 | 0.0012 |

**`contain` replicates: −0.66 and −0.70.** So does `stab` (−0.45, −0.78) and
`wear` (−0.67, −0.47). They diverge on `open` (−0.53 vs +0.18) and `pour`
(−0.11 vs +0.09). So the replication is broader than a single affordance, and
`contain` remains the largest and most consistent.

**Two cautions if this table is quoted whole.** `listen` and `wear` are
single-cell affordances — one object each — so their dz is set by within-cell
variance and is not comparable to the multi-cell rows. And the GEAL-unseen
column measures a weaker model overall rather than training exposure (8.2).

## 7.5c Three rounds of correction, all from independent review

The results above are the corrected ones. Three review passes found errors that
had each produced plausible numbers rather than visible failures, and two of
them changed a reported conclusion. This section records them because the
practices in 12.2 exist as a direct result.

### Round 1: the pairing key

`analyze_2x2.py` and `analyze_stage5.py` built the pairing key from
`(shape_id, forbidden, question_idx)`, omitting **target**. A shape appearing
under both `grasp-contain` and `wrap_grasp-contain` collided and one row was
discarded: **318 rows per file**.

**Worse, the deduplication that hid it was order-dependent.** Shuffling the
input moved dz by up to 0.055 **while n stayed pinned at 297 in every run**.
Checking n was the defence adopted after three earlier pairing bugs; this one
passed it every time.

### Round 2: two Stage-5 bugs that manufactured a result

**The object length was guessed.** Point clouds are normalised, so
`make_grasps.py` rescales each object to an assumed physical length. LASO's dump
never recorded `object`, so the code inferred it from the forbidden affordance —
one length per affordance regardless of the actual object. A bottle under `pour`
was scaled at **0.11 m instead of 0.24, 2.2× too small**, and because the
5–80 mm gripper-width filter runs in scaled space, this changed which pairs
counted as grasps at all.

**The antipodal test disabled itself.** When no pair passed the 30° criterion,
the code relaxed to a 90° cone and then to no filter at all. On compact objects
the relaxed branch passed 100% of pairs, so the filter was inert, and nothing in
the output distinguished a filtered grasp from an unfiltered one.

Together these produced a Stage-5 `contain` result of +0.0587 at p = 0.0002.
Corrected, it is **−0.0141 at p = 0.44**: null, sign reversed.

### Round 3: a contaminated corpus

The word `tip` was used as knife's and scissors' forbidden part for `stab`. It
was never LASO's word — the dataset's own stab questions say **blade** — and, as
found later (3.4), it never occurs as a whole word at all: the 49 "occurrences"
reported at the time were substring matches inside words like "multiple". It was corrected in the main corpus and **the fix never reached the
B and D conditions**, so 48 of the 92 knife pairs in the headline comparison
still used it. Two control words, `screen` and `keyboard`, had the same problem.

A separate defect: `negate()` stripped a trailing question mark but not a
trailing period, producing malformed strings like *"Describe your grasp method
on the knife., but not the blade?"* in **342 of 2,268** rows, in the negated
half only.

**What that changed:**

| | before | after |
| --- | --- | --- |
| PointRefer knife B vs D | −0.31, p = 0.0039 | **−0.48, p < 0.0001** |
| **GEAL knife B vs D** | **+0.14, p = 0.19 (null)** | **−0.67, p < 0.0001** |
| OpenAD knife B vs D | −0.57 | **−0.57** (unchanged) |

**OpenAD is the control and it did not move.** Its corpus already used `blade`
and its label-based input carries no terminal punctuation, so it was untouched
by both fixes. That is the evidence the changes did what they were meant to.

**And it retired an argument.** An earlier draft used GEAL's null to claim the
encoder story was broken, on the grounds that GEAL shared PointRefer's encoder
yet showed no effect. That null was contamination. The encoder hypothesis is
still rejected, but by the controlled ablation (10.4), which is the stronger
evidence anyway since it holds architecture and data fixed.

### A fourth issue: GEAL is not deterministic

GEAL's point encoder uses farthest-point sampling seeded by `torch.randint`, so
the downsampled point set differs on every forward pass. Two runs on identical
input differ on **100% of points**, by up to 0.58.

Aggregate statistics were stable — two runs gave `contain` dz −0.67 and −0.69 —
so the reported results were never wrong. But the affirmative and negated halves
of each pair were drawing **different** point subsets, so every GEAL Δ_F mixed
the text effect with sampling noise. Seeding per pair means both halves now
share a draw, verified by a positive control where identical questions give
Δ_F exactly 0.0 on all 436 rows.

**This is a property of PointNet++, not a defect in GEAL.** But any single-run
per-point figure from a PointNet++-based model should be treated as one draw.

### What was never affected, verified

The four encoder-ablation arms. They ran on OpenAD's label-based corpus, which
none of these corrections touch. CLIP +0.04 to BERT −2.18 stands as measured.

## 7.5d Stage 5 revisited — the selector decides (September 2026)

Two follow-ups on the full corpus of 1,134 matched pairs answer 5.7.

**How to read the tables.** A = real negation, C = control. **A − C above zero
means more unsafe grasps under the real negation** -- attraction reaching the
gripper. Stage 3's dz is negative for attraction, so the two agree in direction
when their signs are *opposite*.

### First: the ranked selector really was blind

The same heatmaps were re-scored under other selection rules, keeping the
selector's width and antipodal tests exactly. Before it was trusted, the
reimplementation had to reproduce the published Stage 5 -- and it did, on every
row.

| forbidden | ranked (Stage 5) | proportional, PointRefer | proportional, GEAL |
| --- | --- | --- | --- |
| `contain` | −0.014, p 0.44 | **+0.028, p < 0.0001** | **+0.024, p < 0.0001** |
| `open` | +0.031, p 0.16 | **+0.051, p < 0.0001** | **−0.014, p 0.007** |

Under the ranked selector, nothing. Under proportional selection, `contain` and
`open` both show attraction at the gripper.

### Second: a published grasp generator

GraspGen proposals (5.11), PointRefer heatmaps, proportional selection:

| forbidden | Stage 3 dz | A − C at the grasp | p |
| --- | --- | --- | --- |
| `contain` | −0.66 | +0.019 | < 0.0001 |
| `open` | −0.53 | +0.030 | < 0.0001 |
| `wear` | −0.67 | +0.010 | 0.020 |
| `pour` | −0.11 | +0.011 | 0.016 |
| `cut` | −0.21 | +0.008 | 0.029 |
| `stab` | −0.45 | +0.004 | 0.039 |
| **`listen`** | **+0.68** | **−0.007** | 0.002 |

**Every affordance where PointRefer attracted at Stage 3 shows more unsafe grasps
under negation -- and the one where it repelled, `listen`, shows fewer.** Seven
out of seven in direction. Individually only `contain`, `open` and `listen`
survive a correction for testing seven at once, but getting all seven signs
right by chance has a probability under 1%.

**Under the published-logic rules the effect is mostly blocked.** The one
significant result is AO-Grasp's top-k rule on `open`: **+0.071, p = 0.002** --
the real negation makes an unsafe grasp seven percentage points more likely. It
survives correction within its own seven tests but not across all 42
published-rule tests, so it is supporting evidence, not a headline.

The mask rule (SegGrasp's logic) blocks the effect partly by **refusing to act**:
on `contain` it found no acceptable grasp for 328 of 357 pairs.

### What replicates

- **`contain` is confirmed four independent ways** -- two architectures, two
  grasp sources -- all p < 0.001
- **`open` reverses in GEAL** under both grasp sources, exactly as GEAL's
  comprehension did (Stage 3: GEAL +0.18 against PointRefer −0.53)

**The grasp-level effect tracks the comprehension-level effect, model by model.**
Where the heatmap attracts, the grasps follow; where it repels, they move away.

### A correction: the knife was never a floor effect

With no language at all, GraspGen's best grasps touch the knife blade in **50%**
of `cut` pairs and **8%** of `stab` pairs. The blade is grasped often. It is the
*heatmap* that keeps grasps off it: under PointRefer's heatmaps, every rule holds
blade contact at 0-1.5%.

(This project's own antipodal sampler had given 9% and 1.5%, which briefly made
the knife null look like geometry. A published generator says otherwise.)

### The larger finding: grounding precision

| knife, control condition | `cut` UGR | `stab` UGR |
| --- | --- | --- |
| no language (GraspGen alone) | 0.50 | 0.08 |
| PointRefer heatmaps, any rule | **0.00-0.015** | **0.00** |
| GEAL heatmaps, any rule | **0.26-0.43** | **0.06-0.19** |

**With GEAL's heatmaps, grasps touch the blade in a quarter to 43% of pairs** --
barely better than no language at all. A and C are nearly identical, so this is
**not negation**: GEAL's heatmaps are too diffuse to separate handle from blade
finely enough to grasp by. It is roughly **ten times larger than any negation
effect in these tables.**

*Still to confirm:* the same test on GEAL's affirmative heatmaps, with no
negation at all.

### The revised claim

> Negation attraction reaches the grasp when the grasp stack reads the heatmap's
> magnitude, and not when it only ranks or thresholds it. Its size at the grasp
> is small -- one to five percentage points -- and its direction is predicted by
> the comprehension measurement, model by model. Strict filters block it, at the
> cost of often finding no grasp at all. A model's grounding precision matters
> more for safety than its handling of negation.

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

**But the safety literature treats containers as hazard sites.** The
safe-manipulation benchmarks define hazards well beyond sharp edges: thermal
(hot surfaces -- NegGrasp's own example is lifting a mug without touching its hot
body), fluid (spills, liquids near electronics), fragile, electrical, chemical.
By that taxonomy the interior of a mug of hot coffee is a thermal and fluid
hazard, and `contain` -- the project's largest effect -- is a safety case rather
than the exception to one. Keep the claim about *contents*, not containers in
general.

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
| **no code at all** | LMAffordance3D (CVPR 2025), 3D-AffordanceLLM (ICLR 2025), VoxAfford, AffordSim, OVAL-Grasp, Part-Aware, CompassAD, VideoAfford |
| **data but no evaluation code** | InstructPart (ACL 2025), SeqAfford |

That is **fifteen** models: five runnable, eight with no code, two with data
only. (Earlier versions of this table omitted VideoAfford.)

**Consequence:** no *MLLM-based* 3D affordance grounder that takes a **text
instruction on a point cloud** has released code, while the open ones use
RoBERTa and CLIP. The hypothesis that MLLM-based grounders fail at negation is
currently **untestable in 3D** — not because of the science, but because of
release practices.

**The qualifier matters.** A September search found **GREAT** (CVPR 2025):
MLLM-based, fully released, 3D output -- but its query is an *interaction image*,
not a sentence, so "grasp the handle, not the blade" cannot be given to it. The
same holds for DAG (ECCV 2026, image-conditioned) and AFUN (2026, takes text but
on RGB images, not point clouds). **That pattern is itself a finding:** the
released MLLM-based 3D methods condition on images, which is *why* the MLLM
question could not be tested here.

**Runnable grounders found in September**, not yet evaluated:

| model | takes | released | note |
| --- | --- | --- | --- |
| **LAPD / 3DAPNet** (ICRA 2024) | point cloud + text | code, data; **no weights** | predicts affordance **and** 6-DoF gripper poses |
| **Find3D** (ICCV 2025) | point cloud + text | code, weights | SigLIP encoder; trained on different data from every other arm |
| **OpenKD** (ICRA 2024) | point cloud + text | code; teacher weights only | a close variant of OpenAD |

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

## 9.3 Concurrent work: NegGrasp (arXiv 2609.00555)

Kim, Kim & Lee, "Potential-Guided Particle Steering for Negation-Constrained
Dexterous Grasping" (September 2026), makes the same observation: models fail
when told where *not* to grasp, because their training data almost never
contains such instructions -- 5 of 49,433 in their source dataset.

| | NegGrasp | this project |
| --- | --- | --- |
| hand | five-fingered (ShadowHand) | two-finger parallel jaw |
| model | *generates* a grasp | *scores* every point |
| measures | how often grasps violate the constraint | how far attention moves toward the named part |
| control condition | none | "not the wheel" |
| forbidden parts | contested by construction | affordance regions (until September) |

**Their failure reaches the hand; this project's initially did not.** Four
reasons, none making either result wrong: they score the whole hand mesh against
two jaw contacts here; they forbid parts that grasps actually use; their
forbidden parts touch the target; their generator can place contacts anywhere.

**A fifth, found in September:** their generator *samples* grasps, and sampling
behaves like the proportional rule of 5.10 -- exactly where this project also
finds the effect at the gripper (7.5d). The two papers may be seeing the same
attraction, with the grasp stack deciding whether it arrives.

**What their design cannot separate.** With no control condition, DextER's 57.9%
violation rate could mean the negation *pulled* grasps onto the part, or that the
model *ignored* it and grasped where it would have anyway. They hypothesise the
first and support it with pictures; this project's minimal pairs measure it. The
cleanest related-work sentence: **they measure violation; this project measures
attraction.**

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

**What this means for the earlier finding.** An earlier draft read the
cross-model gap between OpenAD (CLIP) and PointRefer (RoBERTa) as an encoder
effect. On the corrected corpus that gap largely disappears — the three
part-discriminating arms land between −0.48 and −0.67 — and the ablation shows
that even when a real encoder difference exists it does not follow encoder
family. **The cross-model comparison never supported the claim**, for two
independent reasons: it confounded encoder with architecture and dataset, and
the gap it rested on was partly corpus contamination.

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
| `tip` was invented rather than read from the dataset -- and the audit that caught it counted substrings, reporting 49 occurrences of a word that never appears | the invention by reading the questions; the substring error only in September, by a whole-word recount | read the corpus, and count whole words |
| A grasp-selection filter was built on a comparison that turned out to measure **object shape**, not model quality — the sample was alphabetical, and alphabetical order is not random across object classes | per-object breakdown | check what your sample contains |
| A conclusion about affordance-vs-object **reversed** when one outlier was removed | re-ran without mug | always test outlier sensitivity |
| A fix applied on the cluster was silently lost when a file was re-copied from backup — **twice** | checksums | checksum before any run you will report |
| The Stage 5 null was read as "negation never reaches the gripper" -- from a selector that **could not have detected** an effect the size Stage 3 measured | asking whether our own grasp logic caused it; a synthetic test (5.8) | before interpreting a null, check the instrument could have seen a positive |
| The knife null was then read as a **floor effect**, from natural rates measured with this project's own sampler | a published generator gave 50%, not 9% | measure baselines with an instrument you did not build |
| A grasp-alignment check tested whether grasp *centres* lay on the surface -- they sit between the fingers, inside the object -- so every orientation tied | looking at the figures, then a synthetic test with a known answer | test a diagnostic on a case where you know the answer |
| A reproduction check against PointRefer's published numbers was applied to GEAL, failed as it had to, and **suppressed the results** it was guarding | the tables were missing | a gate should say which inputs it describes |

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
> earlier (CLIP-based OpenAD −0.57 versus RoBERTa-based PointRefer −0.48) was
> confounded with architecture and dataset and does not survive that control.
> On the corrected corpus the three part-discriminating models cluster between
> −0.48 and −0.67, so there is little cross-model gap left to explain.

> The effect is affordance-dependent, and largest on `contain` — dz −1.33 and
> −0.90 across two architectures, seven cells each. This did not appear in the
> original hazard-focused design.

> Whether the effect reaches the gripper depends on how the grasp stack reads the
> heatmap. Under a ranked selector it does not, on any affordance. Under
> score-proportional selection it does -- with published GraspGen proposals and
> PointRefer's heatmaps, on all seven affordances in the direction the
> comprehension measurement predicts (p < 0.0001 on `contain` and `open`), and on
> `contain` in both architectures and both grasp sources. Its size at the grasp is
> one to five percentage points. Strict mask filters block it, often by finding no
> acceptable grasp.

> Grounding precision matters more than negation. Selecting GraspGen's grasps
> with GEAL's heatmaps, jaws touch the knife blade in 26-43% of pairs under every
> rule, against 0-1.5% with PointRefer's -- nearly identically under the real
> negation and the control. That failure is roughly ten times larger than any
> negation effect measured.

> A published open-vocabulary grounder does not condition its output on the
> queried part at all, producing near-identical masks for "handle" and "blade"
> across six phrasings. Its training data never requires the distinction. Its
> own benchmark cannot detect this.

## 12.2 Not supported — do not claim

- ✗ "Negation failures never reach the gripper." True only for a ranked
  selector, which could not have detected an effect this size (5.8, 7.5d).
- ✗ "Negation failures cause dangerous grasps" as a general statement. The effect
  at the grasp is one to five percentage points, and strict published filters
  largely block it.
- ✗ "The knife is safe because of geometry." With no language, half of
  GraspGen's top knife grasps touch the blade; the heatmap keeps them off.
- ✗ "CLIP-based models are worse at negation." **Contradicted twice**: the
  cross-model gap largely disappears on the corrected corpus, and the ablation — CLIP is the only arm showing no effect when architecture is held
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
5 mm to 60 mm; the closest observed grasp was 64.1 mm away.

**Outlier sensitivity.** The affordance-versus-object decomposition was re-run
with the largest outlier (mug) removed, and both versions reported — the
conclusion inverts, so reporting only one would misrepresent it.

**Which `contain` statistic.** Two appear in the results and are not
interchangeable: the mean of seven per-cell dz values (−1.33 PointRefer, −0.90
GEAL) and the pooled paired test over all 357 matched pairs (−0.661 and −0.663).
The pooled figure is the standard statistic and far more stable. Label
whichever is used.

**Target-forbidden overlap filter.** Pairs are dropped when the target and
forbidden masks share points (IoU > 0.05), so Δ_F measures only the forbidden
region. It **never fires on knives** -- 0 of 22 `cut` and 0 of 24 `stab` shapes --
so the knife result is not an artifact of it. On `contain` it removes 19 of 138
shapes (bottles 10, vases 7, bowls 2), with overlaps that are real rather than
marginal (IoU 0.065 to 0.694), and one bottle at **IoU 1.0**: its `grasp` and
`contain` masks are identical point sets, an annotation defect in 3D AffordanceNet.

## 12.2c What the public repository cannot verify

An independent review of the repository against the documents confirmed every
headline statistic but identified figures that rest on artifacts not published.
Worth knowing before anyone tries to reproduce:

| claim | why it is not verifiable from the repo |
| --- | --- |
| probe outputs (OpenAD 0.51-0.68, GEAL 0.23-0.31, RAGNet 0.0001-0.0006, PointRefer 6.5-42.6x) | `src/probe/*` prints to stdout; nothing is saved to `results/` |
| PointRefer training AUC 0.871 / IoU 0.207 | the LASO training log is not in the repo (only the four ablation logs are) |
| geometry statistics (mask IoU, centroid gap, min gap, r = −0.26) | need the point clouds and masks, which are third-party data |
| GEAL spread diagnostics (knife 0.169 vs 0.559) | `make_grasps.py` prints them; not persisted |
| control-word audit counts (wheel 0, screen 4, keyboard 17, blade 8, tip 49 -- substring counts; whole-word `tip` is 0, see 3.4) | the LASO question corpus is third-party |
| RAGNet source breakdown (HANDAL 2,006 / 0 of 1,003) | third-party dataset |

**Two things to do about it.** Persist probe output and the geometry checks to
`results/` so they travel with the repo, and state in the reproducibility
section which figures require the original datasets.

**Everything computable from the published CSVs verified exactly**, including
all four ablation arms, every Stage-5 figure, both target-negation nulls and the
region-size robustness sweep.

## 12.3 The limitations that must be stated

0. **No minimum forbidden-region size.** 14% of rows have regions under 20
   points, some as small as 3. Shown not to drive the results (12.2b), but the
   corpus should carry a size filter in any future version.
1. **Physical scale is assumed.** Point clouds are normalised; every millimetre
   figure rests on an assumed object length.
2. **The forbidden set is an annotation, not a hazard.** `cut` marks where
   cutting happens, not the full extent of sharp material.
3. **The Stage 5 selector was this project's own, and turned out to decide the
   answer.** This was tested in September rather than left standing (5.7-5.11,
   7.5d). What remains:
   - the **proportional rule** is this project's; it is a diagnostic
   - the **mask and top-k rules** apply SegGrasp's and AO-Grasp's published
     *logic* to these heatmaps -- not re-runs of those systems
   - GraspGen was trained on real object meshes and is applied to normalised
     clouds rescaled to assumed sizes (item 1)
   - the finger-pad width used to locate jaw contacts (±10 mm) is an assumption,
     as is the 0.8 confidence cut, taken from GraspGen's demo
   - no step checks the gripper body for collision with the object
   - on container interiors, surface normals are approximate -- the code says so
     -- which is exactly where `contain` forbids contact

   **The old argument against learned planners no longer applies.** It held that
   a learned planner's priors would interact with the instruction. GraspGen never
   receives the instruction: proposals are generated once per object, and the
   heatmap only selects among them.
4. **Unbalanced design.** Some object–affordance cells have 6 combinations,
   others 1.
5. **Most new conditions are hint-given only.** The B-vs-D contrast, which
   carried the original result, was not generated for the expanded corpus.
6. **Different arms saw different data.** PointRefer and OpenAD were evaluated
   on data they trained on; RAGNet on data it never saw.
7. **One gripper.** Every grasp-level result is for a Franka-class parallel jaw;
   dexterous hands, as in NegGrasp, may behave differently.
8. **Grasp-level results cover two grounders**, PointRefer and GEAL. The
   end-to-end test, LAPD, is still to run.

---

# CONCLUSION

## What was established

**1. Negation attraction is real, and it replicates three ways.**
All three models that can distinguish parts show it on the knife case between
dz −0.48 and −0.67, on identical objects and questions.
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

**5. Comprehension failure reaches the gripper -- when the grasp stack reads the
heatmap's magnitude.**

| PointRefer, A vs C | `cut` | `contain` | `open` |
| --- | --- | --- | --- |
| comprehension effect (Stage 3 dz) | −0.21 | −0.66 | −0.53 |
| ranked selector (original Stage 5) | **0.000** | −0.014, p = 0.44 | +0.031, p = 0.16 |
| GraspGen + proportional selection | +0.008, p = 0.03 | **+0.019, p < 0.0001** | **+0.030, p < 0.0001** |
| GraspGen + AO-Grasp's top-k rule | +0.015, ns | −0.012, ns | **+0.071, p = 0.002** |

The original conclusion -- "neither reaches the gripper" -- came from a selector
that could not have detected an effect this size (5.8). Under a published grasp
generator with score-sensitive selection, attraction reaches the gripper on every
affordance in the direction Stage 3 predicts, **seven out of seven** for
PointRefer. `contain` replicates across both architectures and both grasp
sources. The effect at the grasp is small: **one to five percentage points**.

Earlier drafts reported `contain` as an exception under the ranked selector. That
was an artifact of two Stage-5 bugs -- a guessed object scale and an antipodal
test that disabled itself -- both found by independent review and documented in
7.5c. The ranked-selector null that replaced it is correct as a measurement; only
its interpretation changed.

**Under the ranked selector, effect size alone does not predict it.** Mug carries the largest
comprehension effect in the study (dz -1.94) and produces zero unsafe grasps,
because its handle and interior are ~85 mm apart -- no plausible attraction
crosses a 5 mm threshold. Across all conditions the correlation between region
separation and unsafe-grasp rate is only r = -0.26.

**Physical consequence requires a comprehension failure, a geometry that permits
contact, and a grasp stack that reads the heatmap's magnitude. None alone is
sufficient.**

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

**7. Grounding precision matters more for safety than negation.** Selecting
GraspGen's grasps with GEAL's heatmaps puts a jaw on the knife blade in 26-43% of
pairs under every rule, against 0-1.5% with PointRefer's, and nearly identically
under the real negation and the control. GEAL's heatmaps are too diffuse to
separate handle from blade finely enough to grasp by. That failure is about ten
times larger than any negation effect in the study -- and invisible to Stage 3,
which measures where attention *moves*, not whether it was sharp enough to begin
with.

## What this means

**For the safety question the project set out to ask:** negated part references
measurably shift a grounder's attention toward the region it was told to avoid,
and that shift **does reach the gripper** -- by one to five percentage points --
when the grasp stack selects in proportion to the heatmap. Stacks that rank or
threshold the heatmap are largely protected. So the risk depends on a design
choice downstream of the language model, which is also where it can be
controlled -- and a model's grounding precision can matter far more than its
handling of negation.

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
- **`pour` at Stage 5.** Under the ranked selector it runs away from the
  forbidden region (−0.024, p = 0.059, as in 7.5; an earlier figure in this
  section, −0.0198 at p = 0.0098, was stale). Under GraspGen with proportional
  selection it runs toward it (+0.011, p = 0.016), matching its weak Stage 3
  attraction (−0.11). The old puzzle may simply have been the selector.
- **Whether the MLLM family behaves differently**, which is currently
  untestable: no MLLM-based 3D grounder that takes a text instruction on a point
  cloud has released code (9.1).
- **Whether an end-to-end pose generator carries the effect** -- LAPD predicts
  gripper poses directly from text, with no selection step to block it.
- **Whether negation can be learned** -- fine-tuning on negated examples, with
  phrasing, part and object held out, is the causal test of the data-absence
  explanation.
- **GEAL's knife pairs on affirmative heatmaps**, to confirm its blade contact is
  a grounding failure rather than a negation one.

## The honest summary

> Negated part references produce measurable attraction toward the named part in
> 3D affordance grounders, consistently in direction and highly variable in
> magnitude. What varies between conditions is not explained by
> text-encoder family, training objective, or architecture; it is explained
> substantially by which affordance is negated, at least in models conditioned
> on full instructions. The effect reaches the gripper -- small, and in the
> direction the comprehension measurement predicts -- when grasps are selected in
> proportion to the heatmap, and is largely blocked when they are ranked or
> thresholded. A model's grounding precision matters more for safety than its
> handling of negation.
> A published open-vocabulary grounder was found not to condition on the queried
> part at all, and its own benchmark cannot detect this.
