#!/bin/bash
# One-time setup on a Roihu GPU node (aarch64): venv with unbabel-comet on top
# of the PyTorch module, plus the COMET model in $HF_HOME.
# Submit from the synced metaeval/ directory:  sbatch --account=<project> roihu/setup.sbatch
#SBATCH --job-name=comet-setup
#SBATCH --partition=gputest
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1 --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --output=roihu/logs/%x_%j.out

set -euo pipefail
[ -f roihu/config.sh ] || { echo "roihu/config.sh missing: cp roihu/config.sh.example roihu/config.sh and set PROJECT"; exit 1; }
source roihu/config.sh
module load "$PYTORCH_MODULE"
mkdir -p "$HF_HOME"

if [ ! -d "$VENV" ]; then
  python3 -m venv --system-site-packages "$VENV"
fi
source "$VENV/bin/activate"

# Keep the module's torch: pin the installed version so pip cannot replace it.
TORCH_VERSION=$(python -c "import torch; print(torch.__version__)")
CONSTRAINTS=$VENV/constraints.txt
printf 'torch==%s\nsetuptools<81\n' "$TORCH_VERSION" > "$CONSTRAINTS"
echo "module torch: $TORCH_VERSION"
pip install --upgrade pip
# transformers 5 / huggingface_hub 1.x break COMET 2.2 ("Unsupported type for
# field 'import_name'"); pin the combination tested locally (4.57 / 0.36).
# The module also ships `kernels` 0.16 (needs huggingface_hub>=1.10), which
# transformers 4.x imports and which then crashes; install the range
# transformers 4.57 declares (>=0.6.1,<=0.9) into the venv to shadow it.
pip install -c "$CONSTRAINTS" "unbabel-comet>=2.2" "setuptools<81" \
    "transformers>=4.40,<5" "huggingface_hub>=0.30,<1.0" "kernels>=0.6.1,<=0.9"
# Re-running this job on an existing venv repairs it: the explicit specs above
# up/downgrade transformers and huggingface_hub inside the venv (no --force-reinstall).
pip list 2>/dev/null | grep -i -E "^(torch|transformers|huggingface.hub|kernels|tokenizers|lightning|pytorch-lightning|torchmetrics|unbabel-comet|numpy|setuptools) "
pip check || echo "WARNING: pip check reported conflicts (see above)"

python - <<'EOF'
import torch, transformers, huggingface_hub, comet
print("transformers", transformers.__version__, "huggingface_hub", huggingface_hub.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
assert torch.cuda.is_available(), "no GPU visible"
EOF

# Pre-download the model (needs internet from the compute node; if this fails,
# run the same line on the login node roihu-gpu.csc.fi with the venv active).
python run_comet.py --download-only --model "$MODEL" --out-dir comet_scores
echo "setup OK"
