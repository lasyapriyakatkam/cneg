#!/bin/bash
#SBATCH --job-name=c1_eval3
#SBATCH --partition=rtx-batch,rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --exclude=a0016
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%j.out
# Candidate 1 pilot evaluation: select epochs on val, score on test, go/no-go. Resumable.
set -euo pipefail
export CNEG=/scratch/katkam_l_neu/cneg HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate cneg_laso
python3 $HOME/cneg-main/src/c1/eval_c1.py --runs $HOME/c1_runs/pilot_v3 --classes knife,mug,bottle --avail-tol 0.05
