#!/bin/bash
#SBATCH --job-name=c1_rev
#SBATCH --partition=rtx-batch,rtx-devel
#SBATCH --gpus=1
#SBATCH --exclude=a0016
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%j.out
# Cost test: dump the reverse corpus through PointRefer and GEAL (seen), the same models,
# checkpoints and arguments as scripts/redump_corpora.sh. Output goes to /home (GOTCHAS:
# analysed data must not live on scratch). Each arm has its own conda env.
set -euo pipefail
CNEG=/scratch/katkam_l_neu/cneg
REPO=$HOME/cneg-main
DATA=$CNEG/data/LASO_dataset
PAIRS=$REPO/benchmark/cneg_pairs_reverse.csv
OUT=$HOME/cneg_heatmaps_rev
export HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
[ -f "$PAIRS" ] || { echo "ABORT: $PAIRS missing - run scripts/c1/make_reverse_corpus.py first"; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"
nvidia-smi -L | head -1
mkdir -p "$OUT"

conda activate cneg_laso
python3 $REPO/src/dump/dump_heatmaps_laso.py --repo $HOME/grounders/LASO \
  --ckpt $HOME/cneg_ckpts/best_model-cneg_seen_ng40_at_8.24_3.6.37.pt \
  --data $DATA --split test --n-groups 40 --pairs $PAIRS --out $OUT/pointrefer_rev
conda deactivate

conda activate cneg_geal
python3 $REPO/src/dump/dump_heatmaps_geal.py --repo $HOME/grounders/geal \
  --ckpt $HOME/grounders/geal/ckpt/laso_seen.pt \
  --data $DATA --split test --pairs $PAIRS --out $OUT/geal_rev
conda deactivate

echo "DONE: $(ls $OUT/pointrefer_rev/*__aff.npy | wc -l) PointRefer, $(ls $OUT/geal_rev/*__aff.npy | wc -l) GEAL heatmaps"
