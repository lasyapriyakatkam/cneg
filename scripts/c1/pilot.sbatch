#!/bin/bash
#SBATCH --job-name=c1_pilot
#SBATCH --partition=rtx-batch,rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=a0016
#SBATCH --array=0-3
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%A_%a.out
# Candidate 1 pilot (design doc section 7): knife, mug, bottle; 1 seed; 6 epochs.
set -euo pipefail
export CNEG=/scratch/katkam_l_neu/cneg HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate cneg_laso
NAMES=(B1 B4 D1_lam1 D1_lam5); ARMS=(B1 B4 D1 D1); LAMS=(1 1 1 5)
i=$SLURM_ARRAY_TASK_ID
nvidia-smi -L | head -1
python3 $HOME/cneg-main/src/c1/train_c1.py --arm ${ARMS[$i]} --lam ${LAMS[$i]} \
  --classes knife,mug,bottle --epochs 6 --seed 0 --out $HOME/c1_runs/pilot/${NAMES[$i]}
