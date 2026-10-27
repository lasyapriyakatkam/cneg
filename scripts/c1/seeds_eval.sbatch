#!/bin/bash
#SBATCH --job-name=c1_seval
#SBATCH --partition=rtx-batch,rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:55:00
#SBATCH --exclude=a0016
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%j.out
# Score every frontier run at its last epoch (resumable), then report and plot (design doc section 16).
set -euo pipefail
export CNEG=/scratch/katkam_l_neu/cneg HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cneg_laso
python3 $HOME/cneg-main/src/c1/frontier_c1.py --runs $HOME/c1_runs/frontier --classes knife,mug,bottle
conda activate graspgen                     # matplotlib for the plot; CPU only
python3 $HOME/cneg-main/src/c1/frontier_c1.py --runs $HOME/c1_runs/frontier --report-only
