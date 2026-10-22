#!/bin/bash
#SBATCH --job-name=oa_tip
#SBATCH --partition=rtx-batch,rtx-devel
#SBATCH --gpus=1
#SBATCH --exclude=a0016
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%A_%a.out
ENCS=(clip roberta minilm bert); E=${ENCS[$SLURM_ARRAY_TASK_ID]}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cneg_openad
export CNEG=/scratch/katkam_l_neu/cneg HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
OUT=$HOME/cneg_heatmaps/openad_abl_${E}_v1
python3 ~/cneg-main/src/dump/dump_heatmaps_openad.py --repo ~/grounders/openad \
  --ckpt ~/cneg_ckpts/openad/openad_abl_${E}/best_model.t7 --text-encoder $E \
  --data ~/datasets/openad/full_shape_val_data.pkl \
  --pairs ~/cneg-main/benchmark/cneg_pairs_openad.csv --out $OUT
ln -sfn $OUT $CNEG/heatmaps/openad_abl_${E}_v1
