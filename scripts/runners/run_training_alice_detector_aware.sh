#!/bin/bash

set -euo pipefail

export TF_USE_LEGACY_KERAS=1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

OMNILEARN_ROOT="${OMNILEARN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
TRAIN_DIR="${TRAIN_DIR:-$OMNILEARN_ROOT/data/qgml_reconstructed_577_balanced/train}"
VALIDATION_DIR="${VALIDATION_DIR:-$OMNILEARN_ROOT/data/qgml_reconstructed_577/validation}"
NORMALIZATION_FILE="${NORMALIZATION_FILE:-$OMNILEARN_ROOT/data/qgml_reconstructed_577_balanced/alice_detector16_normalization.npz}"
LOG_DIR="${LOG_DIR:-$OMNILEARN_ROOT/logs}"

BATCH="${BATCH:-256}"
EPOCHS="${EPOCHS:-30}"
LR="${LR:-3e-4}"
WARM_EPOCHS="${WARM_EPOCHS:-3}"
PATIENCE="${PATIENCE:-10}"
WD="${WD:-0.1}"
DROPOUT="${DROPOUT:-0.0}"
NID="${NID:-1}"

for directory in "$TRAIN_DIR" "$VALIDATION_DIR"; do
    if [[ ! -d "$directory" ]] || ! find "$directory" -maxdepth 1 -name '*.npz' -print -quit | grep -q .; then
        echo "ERROR: no NPZ shards in $directory" >&2
        exit 2
    fi
done

cd "$OMNILEARN_ROOT"
mkdir -p "$LOG_DIR"

if [[ ! -f "$NORMALIZATION_FILE" ]]; then
    python -m scripts.alice.compute_alice_normalization \
        --train-dir "$TRAIN_DIR" \
        --output "$NORMALIZATION_FILE"
fi

echo "============================================================"
echo "ALICE DETECTOR-AWARE PET FROM SCRATCH"
echo "============================================================"
echo "  architecture    = physics stream + detector stream + cross-attention"
echo "  particle input  = detector16 (continuous TPC/TOF + availability masks)"
echo "  train           = $TRAIN_DIR"
echo "  validation      = $VALIDATION_DIR"
echo "  normalization   = $NORMALIZATION_FILE"
echo "  batch / epochs  = $BATCH / $EPOCHS"
echo "  learning rate   = $LR"
echo "  early stopping  = $PATIENCE epochs"

timestamp=$(date +%Y%m%d_%H%M%S)
python -u -m scripts.alice.train_alice_detector_aware \
    --folder "$OMNILEARN_ROOT" \
    --train-dir "$TRAIN_DIR" \
    --validation-dir "$VALIDATION_DIR" \
    --normalization-file "$NORMALIZATION_FILE" \
    --batch "$BATCH" \
    --epochs "$EPOCHS" \
    --warm-epochs "$WARM_EPOCHS" \
    --patience "$PATIENCE" \
    --lr "$LR" \
    --weight-decay "$WD" \
    --dropout "$DROPOUT" \
    --nid "$NID" \
    2>&1 | tee "$LOG_DIR/alice_detector_aware_${timestamp}.log"
