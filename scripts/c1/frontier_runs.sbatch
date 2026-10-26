#!/bin/bash
#SBATCH --job-name=c1_front
#SBATCH --partition=rtx-batch,rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:15:00
#SBATCH --exclude=a0016
#SBATCH --array=0-5
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%A_%a.out
# Trade-off study (design doc section 15): new knob settings, v3 recipe, seed 0.
set -euo pipefail
export CNEG=/scratch/katkam_l_neu/cneg HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate cneg_laso
NAMES=(D1_lam1 D1_lam5 B4_h0.3 B4_h3 B4_h10 B4_h30); ARMS=(D1 D1 B4 B4 B4 B4)
LAMS=(1 5 1 1 1 1); HAZ=(1 1 0.3 3 10 30)
i=$SLURM_ARRAY_TASK_ID
nvidia-smi -L | head -1
python3 $HOME/cneg-main/src/c1/train_c1.py --arm ${ARMS[$i]} --lam ${LAMS[$i]} --hazard-lam ${HAZ[$i]} --rbs 16 \
  --anchor-lam 20 --freeze-text --classes knife,mug,bottle --epochs 6 --seed 0 \
  --out $HOME/c1_runs/frontier/${NAMES[$i]}
