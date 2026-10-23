#!/bin/bash
#SBATCH --job-name=c1_pilot2
#SBATCH --partition=rtx-batch,rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --exclude=a0016
#SBATCH --array=0-4
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%A_%a.out
# Candidate 1 pilot v2 (design doc section 13): balanced batches; D1 trains prop_mean exactly.
set -euo pipefail
export CNEG=/scratch/katkam_l_neu/cneg HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate cneg_laso
NAMES=(B1 B4 D1_lam2 D1_lam10 D1_lam50); ARMS=(B1 B4 D1 D1 D1); LAMS=(1 1 2 10 50)
i=$SLURM_ARRAY_TASK_ID
nvidia-smi -L | head -1
python3 $HOME/cneg-main/src/c1/train_c1.py --arm ${ARMS[$i]} --lam ${LAMS[$i]} --rbs 16 \
  --classes knife,mug,bottle --epochs 6 --seed 0 --out $HOME/c1_runs/pilot_v2/${NAMES[$i]}
