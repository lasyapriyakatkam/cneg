#!/bin/bash
#SBATCH --job-name=oa_repro
#SBATCH --partition=rtx-batch
#SBATCH --gpus=1
#SBATCH --exclude=a0016
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%j.out
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cneg_openad
export CNEG=/scratch/katkam_l_neu/cneg HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
OUT=$CNEG/repro_bert_$SLURM_JOB_ID
python3 ~/cneg-main/src/dump/dump_heatmaps_openad.py --repo ~/grounders/openad \
  --ckpt ~/cneg_ckpts/openad/openad_abl_bert/best_model.t7 --text-encoder bert \
  --data ~/datasets/openad/full_shape_val_data.pkl \
  --pairs ~/cneg-main/benchmark/cneg_pairs_openad_v3.csv --out $OUT --limit 40
python3 - "$OUT" <<'PY'
import glob, os, sys, numpy as np
new, old = sys.argv[1], os.environ["CNEG"] + "/heatmaps/openad_abl_bert"
d = [float(np.abs(np.load(f) - np.load(f"{old}/{os.path.basename(f)}")).max())
     for f in sorted(glob.glob(f"{new}/*__aff.npy") + glob.glob(f"{new}/*__neg.npy"))
     if os.path.exists(f"{old}/{os.path.basename(f)}")]
print(f"REPRO: compared {len(d)} heatmaps; max abs difference {max(d) if d else float('nan'):.2e}")
PY
