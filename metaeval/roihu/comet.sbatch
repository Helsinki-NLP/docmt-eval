#!/bin/bash
# COMET scoring, one array task per line of roihu/inputs.txt.
# Submit from the synced metaeval/ directory:
#   sbatch --account=<project> --array=1-$(wc -l < roihu/inputs.txt) roihu/comet.sbatch
#   MODEL=Unbabel/wmt22-cometkiwi-da sbatch --account=<project> --array=... roihu/comet.sbatch
# Another input list / output directory (segment-length experiment):
#   sbatch --account=<project> --array=1-$(wc -l < roihu/inputs_chunks.txt) \
#          --export=ALL,INPUTS=roihu/inputs_chunks.txt,OUTDIR=comet_scores_chunks roihu/comet.sbatch
#SBATCH --job-name=comet
#SBATCH --partition=gpumedium
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1 --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=roihu/logs/%x_%A_%a.out

set -euo pipefail
[ -f roihu/config.sh ] || { echo "roihu/config.sh missing: cp roihu/config.sh.example roihu/config.sh and set PROJECT"; exit 1; }
source roihu/config.sh
module load "$PYTORCH_MODULE"
source "$VENV/bin/activate"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
export TOKENIZERS_PARALLELISM=false

INPUTS=${INPUTS:-roihu/inputs.txt}
OUTDIR=${OUTDIR:-comet_scores}
INPUT=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$INPUTS")
[ -n "$INPUT" ] || { echo "no input for task $SLURM_ARRAY_TASK_ID"; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID: $INPUT -> $OUTDIR  model=$MODEL  batch=$BATCH  host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

srun python run_comet.py --inputs "$INPUT" --model "$MODEL" --batch-size "$BATCH" \
     --gpus 1 --num-workers 8 --out-dir "$OUTDIR"
