#!/bin/bash
#SBATCH --job-name=cneg_redump
#SBATCH --partition=rtx-devel
#SBATCH --gpus=1
#SBATCH --exclude=a0016
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%j.out
export CNEG=/scratch/katkam_l_neu/cneg
cd $HOME/cneg-release
bash scripts/redump_corpora.sh
exit $?
