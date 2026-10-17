#!/bin/bash
set -euo pipefail

export TF_USE_LEGACY_KERAS=1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

OMNILEARN_ROOT="${OMNILEARN_ROOT:-$HOME/OmniLearn}"
BATCH="${BATCH:-256}"
EPOCHS="${EPOCHS:-30}"
LR="${LR:-3e-4}"
DROP="${DROP:-0.10}"
PATIENCE="${PATIENCE:-5}"
NID="${NID:-9}"

cd "$OMNILEARN_ROOT"
python -u -m scripts.alice.train_alice_deepsets \
  --folder "$OMNILEARN_ROOT" \
  --batch "$BATCH" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --dropout "$DROP" \
  --patience "$PATIENCE" \
  --nid "$NID"
