#!/bin/bash
#SBATCH --job-name=cneg_rescore
#SBATCH --partition=rtx-devel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%j.out
export CNEG=/scratch/katkam_l_neu/cneg
cd $HOME/cneg-release
bash scripts/regenerate_stage5.sh   || exit 1
bash scripts/regenerate_results.sh  || exit 1
exit 0
