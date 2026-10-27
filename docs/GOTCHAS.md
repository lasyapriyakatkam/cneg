# Known failure modes

Check this list before debugging anything. Most of these bugs **produced plausible numbers rather than errors**, so they don't announce themselves.
Refs: **E** = explainer Part 11, **N** = notes §17–§21, §23.11d.

## Cluster and environment
- **cu118 doesn't run on Blackwell (sm_120).** Use cu128 wheels.
- **Scratch purge** has taken data three times. After any download or extraction:
  - Extract with `tar -xzmf` or `unzip -DD`.
  - Then run `find <dir> -exec touch {} +`.
- **SLURM exit code:** SLURM reports the last command's exit status. Scripts must end with `exit $rc`.
- **Conda in batch jobs:** source `conda.sh` explicitly before `conda activate`.
- **`rtx-batch` rejects CPU-only jobs.** Do downloads on the login node.
- **Wrong conda env** gives confusing tokenizer errors:
  - `cneg_ragnet` pins `transformers==4.31.0` plus `sentencepiece`.
  - `cneg_metrics` can't load the LLaMA tokenizer.
- **GEAL** needs `transformers<4.50`, because v5 removed `batch_encode_plus`. torch 2.11+cu128 works, and the Gaussian rasterizer isn't needed.
- **`cneg_openad`** needs cu128 (not the README's 11.6), plus CLIP installed from git.
- **LASO setup fixes:**
  - `requirements.txt` has hardcoded author paths.
  - `config_seen.yaml` had to be reconstructed.
  - `pairing_num` is missing from the config, which crashes after epoch 0.
  - The correct import is `get_PointRefer`, not `get_PointReferNet`.
  - Always pass `-gpu 0`. The CLI `-bs` overrides the YAML.
- **`eval_lyc.py`:** `pd.set_option('precision', 3)` → `display.precision`.
- **GraspGen:** use the 9-step recipe in N §23.11d. The traps that fail silently:
  - Parse `pyproject.toml` with `tomllib`, not regex; a regex silently dropped 5 deps.
  - Don't use `install_uv_pointnet.sh`, which hardcodes arch 8.6. Build with `TORCH_CUDA_ARCH_LIST=12.0` instead.
  - Install CUDA 12.8 nvcc into the env, because the cluster module is 13.1.
  - Set `CC`, `CXX` and `CUDAHOSTCXX` to `/usr/bin/g++` **before** `conda activate`, and never activate under `set -u`.
  - Pin `PyOpenGL==3.1.0`.
  - `spconv-cu126` works on sm_120.
- **InstructPart masks** are `{0,1}`, not `{0,255}`.
- **Transfers and downloads:**
  - `gdown` 6.x dropped `--remaining-ok`.
  - Multi-part Drive zips need a loop: `for z in all*.zip; do unzip -qDD "$z" -d out; done`.
  - Use `rsync -avP`, not `scp`, for large transfers.

## Data and analysis (the dangerous class)
- **Wrong condition names across arms** made paired tests silently return 0 matches.
- **A pairing key missing `fbd`** halved every pooled n.
- **Target-negation stems** put the negated word in slot 1. This filed control rows under the wrong key, so they could never pair.
- **A 4th pairing bug left `n` pinned at 297** while dz swung by 0.055. A guard that holds a statistic constant isn't a guard. When adding a guard, ask what a *different* bug would do to it.
- **Filename collision:** one file per object overwrote its questions. Stems now include `question_idx`. Losing it once collapsed 642 pairs to 214.
- **Re-copying from backup silently reverted fixes, twice.** Checksum before any reportable run.
- **Wrong auxiliary join:** `analyze_affordance_vs_object.py` once joined OpenAD results against the LASO corpus (972 rows dropped). Always read the `[matched N of M shape_ids]` line.
- **One-cell "averages"** (dz −10.47 once). Check the cell count first.
- **Alphabetical file samples aren't random by class:** the first 20 files are bag and bottle, not knife.
- **Outliers can invert a decomposition** (mug). Always re-run without the largest outlier and report both.
- **p without dz misleads:** at n=1,339, dz 0.06 gives p=0.03. At 80% power, n ≈ 7.85/dz².
- **A fix to one corpus doesn't reach the others.** The shared vocabulary in `src/cneg_vocab.py` exists because of this.
- **342 rows had malformed negations** (N §20).
- **GEAL is not deterministic.** Verify every re-dump (N §21).

## Stage 5
- **Object length was guessed** (Bug A), **the antipodal test disabled itself 30°→90°→off** (Bug B), and **there were two UGR definitions** (Bug C). Together they manufactured a headline result (N §18).
- **The ranked selector can't see a shift the size Stage 3 measures.** Before interpreting a null, check that the instrument could have seen a positive (E 5.8).
- **Measure baselines with an instrument you didn't build.** The project's own sampler gave 9% natural blade contact; GraspGen gave 50%.
- **Grasp centres sit inside the object** (between the fingers). Test diagnostics on a case with a known answer.
- **A gate built for one model suppressed another model's results** (PointRefer reproduction check applied to GEAL). A gate should say which inputs it describes.

## Scratch purge (30 Sep 2026)
- **The purge took the LASO dataset, the LASO checkout, and five working scripts.** Files extracted
  without `-m` keep their archive dates (LASO's tarball is dated Aug 2024), so they look oldest and go first.
- **LASO dataset:** archive in `~/datasets/LASO_dataset.tar.gz` (Google Drive `1P4CwQeSALtUOgzhg1ILCiKovE-tcXlSu`).
  Restore: `tar -xzmf ~/datasets/LASO_dataset.tar.gz -C $CNEG/data/`. Verify: 1,035 shapes in
  `objects_test.pkl`; 1,160 question cells in `Affordance-Question.csv`; `tip` 0 whole-word / 49 substring.
- **Backups of surviving scratch data:** `~/cneg_scratch_backup_2026-09-30/` (heatmaps except
  `ragnet_targetneg`, results, `grasps_graspgen`, working code). Restore each with `tar -xzmf`.
- **Lost working scripts** (`run_eval.py`, `metrics.py`, `analyze_stage5.py`, `test_metrics.py`,
  `typeB_review.py`): the repo versions are the newest surviving. The 6 Sep copies in
  `~/recovered_20260906/` are older.
- **Two v3 corpora existed.** The 5 Sep scratch copy predates the §20 punctuation fix
  (342 malformed `q_neg`, e.g. "the knife., but not the blade?") and lacks `names_target_part`.
  `benchmark/cneg_pairs_test_v3.csv` is authoritative; `pointrefer_v3` and `geal_v3` heatmaps were
  verified 342/342 against it. The stale scratch copies were renamed `*.PRE_S20_DO_NOT_USE.csv`.
- **Analysed data belongs in /home.** The purge emptied all four v2/v3 heatmap folders (Oct 2026);
  restored from `~/cneg_scratch_backup_2026-09-30/` with `tar -xzmf`. ~150 MB total - keep a home copy.
- **PartNet sem_seg h5: sort the file list.** `*_files.txt` lists h5 chunks (1,024 shapes each) in
  non-sorted order; concatenating as listed misplaces whole blocks, so h5 index != split-list index.
  Only categories with >1,024 shapes per split are affected (Chair, Table, ...). Fixed with `sorted()`
  in all three scripts/partnet tools; knife/mug/bottle/scissors results were never affected.
- **OpenAD is stochastic, like GEAL.** Its PointNet++ draws the FPS start with torch.randint
  (models/pointnet_util.py:75), so re-dumps differ point by point (max abs diff ~0.39) while agreeing
  as heatmaps (median r = 0.994, 83% of top-200 points shared; reproduction verified 2026-10-22 with
  best_model.t7). Bit-identity is the wrong test. dump_heatmaps_openad.py does NOT seed per pair, so
  the two halves of a pair get different draws: noise, not bias. Add GEAL-style per-stem seeding
  before any new OpenAD paired comparison.
- **GraspGen scale: four categories use the 20 cm default.** make_grasps.OBJECT_LENGTH_M has no
  entry for bag, earphone, hat or vase, so to_metres() silently uses DEFAULT_LENGTH_M (20 cm). Stage 5
  test proposals, every C1 premise check, and the C1 train/val proposals all share this, so they are
  mutually consistent. Earphone and vase are plausible at 20 cm; bag and hat are undersized. Decision
  2026-10-22: keep the default (option A) and test it with milestone M4b in docs/c1_training_design.md.
- **C1 pilot v1 provenance.** Run 0 (B1) used a train_c1.py that was never committed; first committed
  in a0bd299. That version with --rbs 0 (the default) is behaviourally identical for arms B1, B4 and D1
  (the only other change refactored B2's penalty into a helper), so pilot v1 is consistent. Lesson:
  commit training code BEFORE submitting the job that runs it.
- **Evaluation must be seeded.** PointRefer's PointNet++ draws the FPS start with torch.randint
  (LASO model/pointnet2_utils.py:75). The trainer seeds; eval_c1.py did not, so test numbers varied
  between evaluation jobs. Measured on the Original model (2026-10-28): SegGrasp 27.5-29.6%, refusals
  59.5-62.5%, prop_mean 35.62-36.06%, SIM 0.5905-0.5922; the same seed reproduces exactly. Fixed: seed 0
  inside evaluate_ckpt, which also gives every model identical sampled points.
