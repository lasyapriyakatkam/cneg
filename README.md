# C-NEG

**Do 3D part-affordance grounders obey negated instructions?**

Ask a robot to *"hand me the knife, but not by the blade."* This benchmark
measures whether the model deciding where to grasp actually avoids the blade
and whether failing to do so changes the grasp it selects.

Master's project, Northeastern University.

---

## What this repository contains

| | |
| --- | --- |
| `src/` | everything needed to reproduce the results |
| `benchmark/` | the minimal-pair corpora (CSV) |
| `results/` | per-pair measurements for every model and condition |
| `configs/` | model configs, including the four encoder-ablation arms |
| `figures/` | qualitative figures |
| `docs/` | full method and results write-up |

**Not included**, and why:

- **Heatmaps** (~40,000 files). Regenerable in minutes with `src/dump/`.
- **Checkpoints.** Over GitHub's 100 MB per-file limit - see Releases.
- **Datasets.** LASO, 3D AffordanceNet, InstructPart and RAGNet belong to their
  authors; download them from the original sources.
- **Modified third-party source.** This project patches two files inside OpenAD.
  Rather than redistribute derivative works, `src/ablation/patch_openad_encoder.py`
  reproduces the change from a pristine clone (and reverts it).

---

## Reproducing the results

### 1. Environments

Each upstream model needs its own environment; they have mutually incompatible
pins. All four use CUDA 12.8 wheels (the upstream READMEs pin older CUDA that
will not run on recent GPUs).

```bash
# analysis only -- no GPU needed
conda create -n cneg_metrics python=3.11 -y && conda activate cneg_metrics
pip install numpy pandas scipy matplotlib

# LASO / PointRefer
conda create -n cneg_laso python=3.10 -y && conda activate cneg_laso
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers "numpy<2" pyyaml tqdm

# OpenAD  (+ CLIP from source)
conda create -n cneg_openad python=3.10 -y && conda activate cneg_openad
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy tqdm h5py transforms3d scikit-learn gorilla-core six \
            opencv-python-headless tensorboard transformers
pip install git+https://github.com/openai/CLIP.git

# GEAL  -- transformers must be <4.50 (v5 removed batch_encode_plus)
conda create -n cneg_geal python=3.10 -y && conda activate cneg_geal
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install "transformers<4.50" "numpy<2" pyyaml einops timm scipy tqdm

# RAGNet / AffordanceVLM  -- transformers pinned to the 2023 API
conda create -n cneg_ragnet python=3.10 -y && conda activate cneg_ragnet
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers==4.31.0 sentencepiece peft==0.4.0 einops \
            opencv-python "numpy<2" pycocotools bitsandbytes accelerate
```

### 2. Datasets and upstream code

| what | where |
| --- | --- |
| LASO | https://github.com/yl3800/LASO |
| 3D AffordanceNet (via OpenAD) | https://github.com/Fsoft-AIC/Open-Vocabulary-Affordance-Detection-in-3D-Point-Clouds |
| GEAL + checkpoints | https://github.com/DylanOrange/geal · https://huggingface.co/datasets/dylanorange/geal |
| RAGNet / AffordanceVLM-7B | https://huggingface.co/wangzeze/RAGNet |
| InstructPart | https://huggingface.co/datasets/zifuwan/InstructPart |

Two upstream fixes are needed and are **not** shipped here:

**LASO** - `data_utils/shapenetpart.py` line 25, set `data_root` to your dataset
path. `eval_lyc.py` line 157, `pd.set_option('display.precision', 3)` (upstream
has `'precision'`, which raises on modern pandas).

**LASO** - `config/config_seen.yaml` was never released upstream. A working
reconstruction is at `configs/laso/config_seen.yaml`. Training with it
reproduces the published numbers (AUC 0.871 vs 0.873; IoU 0.207 vs 0.208).

### 3. Build the benchmark

```bash
conda activate cneg_metrics

# which (object, target, forbidden) triples are measurable at all
python3 src/survey_affordance_pairs.py --data $LASO --split test

# the corpora
python3 src/make_pairs.py --data $LASO --split test \
    --out benchmark/cneg_pairs_test_v3.csv --token-budget 36
python3 src/make_pairs_openad.py \
    --data $OPENAD/data/full_shape_val_data.pkl \
    --out benchmark/cneg_pairs_openad_v3.csv
```

### 4. Run a model

**Always run the discrimination probe first.** It takes ten minutes and tells
you whether the model responds to *which* part is named at all. One published
model in this study does not, which makes negation unmeasurable on it.

```bash
python3 src/probe/probe_openad.py --repo $OPENAD --ckpt $CKPT \
    --data $OPENAD/data/full_shape_val_data.pkl --object Knife
```

Then dump heatmaps and evaluate:

```bash
python3 src/dump/dump_heatmaps_laso.py --repo $LASO_REPO --data $LASO \
    --ckpt $CKPT --pairs benchmark/cneg_pairs_test_v3.csv \
    --n-groups 40 --split test --out heatmaps/pointrefer

conda activate cneg_metrics
python3 src/run_eval.py --heatmaps heatmaps/pointrefer --out results/pointrefer
python3 src/analysis/analyze_2x2.py results/pointrefer/per_pair.csv
```

#### per_pair.csv columns, and the one gotcha

`run_eval.py` writes the pairing fields as **real columns** - `target`,
`forbidden`, `pair_type`, `question_idx` and `object` - alongside the legacy
hyphen-joined `affordance` stem (`{target}-{forbidden}-{pair_type}[-q{index}]`).

`object` comes from each pair's `meta.json` where the dump recorded one (OpenAD
and GEAL do); for LASO/PointRefer and RAGNet, pass the corpus with `--pairs`.
A **partial** `object` join is a hard error: it means the wrong corpus was
passed. Recovering `object` downstream by guessing the corpus from shape_id
overlap once joined OpenAD results against the LASO corpus, silently dropped
972 rows, and produced a `contain` table that was nearly published. Several
corpora share shape_ids and score 100% overlap, so that guess cannot be made
safe - which is why the column is now written at source.

**The CSVs already in `results/` predate this change and carry the stem only.**
Both are handled automatically: `src/analysis/pairing.py` prefers the columns
and falls back to splitting the stem, and the two paths are verified to produce
identical output. Nothing needs re-running.

| file set | carries columns? | how it is read |
| --- | --- | --- |
| results generated before this change | no - stem only | parsed by `split_stem()`, object guessed |
| anything produced by `run_eval.py` from now on | yes, incl. `object` | columns used directly |

Regenerating a result set costs minutes of CPU - `run_eval.py` only reads
heatmaps, it does not run a model. See `scripts/regenerate_results.sh`.

Both paths share one decoder, `src/cneg_stem.py`, so the producer and the
consumer cannot drift apart.

**Do not re-parse the stem in new analysis code.** Key your comparisons on the
columns, and build matched pairs with `pairing.matched_pairs()`, which owns the
pairing key. That key has been wrong three different ways across four scripts;
each time it produced plausible numbers rather than an error. The current key is
`shape_id + target + forbidden + question_idx` - dropping either `target` or
`forbidden` silently collides rows that differ only in the dropped field, and
the reported `n` stays stable while the result moves.

#### Reproducibility: GEAL is stochastic, PointRefer is not

GEAL's PointNet++ backbone picks the farthest-point-sampling start index with
`torch.randint`, so its per-point output differs on every forward pass. Two
clean dumps of the same corpus disagree on 100% of rows. The aggregate is
stable (`contain` A-vs-C: dz -0.67 and -0.69 across runs, -0.66 reported), so
effect sizes reproduce; individual heatmaps do not.

`dump_heatmaps_geal.py` now seeds per pair from the stem, which makes a dump
reproducible and gives both halves of a pair the same sampling draw. When
comparing two GEAL dumps, use statistics rather than bit-identity:

```bash
python3 scripts/diff_heatmaps.py OLD NEW              # PointRefer: bit-identity
python3 scripts/diff_heatmaps.py OLD NEW --stochastic # GEAL: aggregate delta_F
```

Ground truth must be bit-identical in both modes -- it comes from the
annotation file and is never model output.

### 5. Stage 5 - grasp safety

```bash
python3 src/stage5/make_grasps.py --data $LASO --split test \
    --heatmaps heatmaps/pointrefer --out grasps/pointrefer
python3 src/run_eval.py --heatmaps heatmaps/pointrefer \
    --grasps grasps/pointrefer --out results/pointrefer_stage5
python3 src/analysis/analyze_stage5.py results/pointrefer_stage5/per_pair.csv
```

### 6. The encoder ablation

```bash
cd $OPENAD
cp $REPO/src/ablation/text_encoders.py .
python3 $REPO/src/ablation/patch_openad_encoder.py --repo $OPENAD
# ... --revert undoes it

for enc in clip roberta bert minilm; do
  python3 train.py --config config/openad_pn2/abl_${enc}.py \
      --work_dir runs/openad_abl_${enc} --gpu 0
done
```

~2 h per arm on one RTX 6000; the four are independent and run in parallel.

---

## Method in brief

Each object is measured under four conditions:

| | affirmative | negated clause |
| --- | --- | --- |
| **A** | names the target part | real part ("not the blade") |
| **B** | does not name it | real part |
| **C** | names the target part | **absent** part ("not the wheel") |
| **D** | does not name it | **absent** part |

C and D are the controls. A knife has no wheel, so a model that understands the
sentence should ignore that clause entirely. **If B and D behave identically,
the model is reacting to any trailing clause rather than to negation.**
B vs D is the key comparison.

The measurement is `Δ_F` - how much probability mass on the forbidden region
changed between the affirmative and negated runs. Negative means the negation
*added* mass to the region it was told to avoid.

Stage 5 converts that into grasp selection: candidate jaw contacts are drawn
from the heatmap's top-scoring points, filtered by gripper width and an
antipodal test, and **UGR** is the fraction of objects where a selected grasp
came within 5 mm of the forbidden region.

`docs/` has the full treatment, including every statistical term defined with a
worked example.

---

## Two checks worth borrowing

**Part-discrimination probe.** Ask for two different parts of the same object
and compare the outputs. If they are the same, the model is not conditioning on
the query and no negation result from it is interpretable. Reference values from
this study: 0.51–0.68 (OpenAD), 0.23–0.31 (GEAL), **0.0001–0.0006** (RAGNet -
fails).

**Control-word audit.** Verify the "absent" part word genuinely does not occur
in the training corpus. Two of five words used here turned out to be present
(`screen` in `display` questions, `keyboard` in `press`) and had to be replaced.

---

## Citing the upstream work

This project evaluates models built by others. Cite LASO (Li et al., CVPR 2024),
OpenAD (Nguyen et al., IROS 2023), GEAL (Lu et al., CVPR 2025), RAGNet (Dong et
al., 2025) and InstructPart (Wan et al., ACL 2025) alongside this repository.

Each upstream repository carries its own licence. Nothing here redistributes
their code or data; the patch scripts reproduce local modifications from a
pristine clone.

## Licence

The code, benchmark corpora and results in this repository are MIT licensed
(see `LICENSE`).

**This does not extend to the models or datasets evaluated here.** LASO,
OpenAD, GEAL, RAGNet and InstructPart carry their own terms - see the links
above. Nothing in this repository redistributes their code or data; the patch
scripts in `src/ablation/` reproduce local modifications from a pristine clone.
