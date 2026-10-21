#!/bin/bash

set -euo pipefail

export TF_USE_LEGACY_KERAS=1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

OMNILEARN_ROOT="${OMNILEARN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
TRAIN_DIR="${TRAIN_DIR:-$OMNILEARN_ROOT/data/qgml_reconstructed_577_balanced/train}"
VALIDATION_DIR="${VALIDATION_DIR:-$OMNILEARN_ROOT/data/qgml_reconstructed_577/validation}"
LOG_DIR="${LOG_DIR:-$OMNILEARN_ROOT/logs}"
NORMALIZATION_FILE="${NORMALIZATION_FILE:-$OMNILEARN_ROOT/data/qgml_reconstructed_577_balanced/alice_detector16_normalization.npz}"

BATCH="${BATCH:-256}"
EPOCHS="${EPOCHS:-30}"
LR="${LR:-3e-4}"
WARM_EPOCHS="${WARM_EPOCHS:-3}"
STOP_EPOCHS="${STOP_EPOCHS:-10}"
WD="${WD:-0.1}"
DROP="${DROP:-0.0}"
NID="${NID:-578}"

for directory in "$TRAIN_DIR" "$VALIDATION_DIR"; do
    if [[ ! -d "$directory" ]] || ! find "$directory" -maxdepth 1 -name '*.npz' -print -quit | grep -q .; then
        echo "ERROR: no NPZ shards in $directory" >&2
        exit 2
    fi
done

mkdir -p "$LOG_DIR"
cd "$OMNILEARN_ROOT"

if [[ ! -f "$NORMALIZATION_FILE" ]]; then
    python -m scripts.alice.compute_alice_normalization \
        --train-dir "$TRAIN_DIR" \
        --output "$NORMALIZATION_FILE"
fi

echo "============================================================"
echo "OmniLearn ALICE Q/G TRAINING FROM SCRATCH"
echo "============================================================"
echo "  input mode    = detector16 (continuous TPC/TOF; no discrete PID assignment)"
echo "  initialization= random"
echo "  train         = $TRAIN_DIR"
echo "  validation    = $VALIDATION_DIR"
echo "  normalization = $NORMALIZATION_FILE"
echo "  batch         = $BATCH"
echo "  epochs        = $EPOCHS"
echo "  lr            = $LR"
echo "  dropout       = $DROP"
echo "  GPU           = $CUDA_VISIBLE_DEVICES"

timestamp=$(date +%Y%m%d_%H%M%S)
log_file="$LOG_DIR/alice_reconstructed_detector16_scratch_${timestamp}.log"

python -u -m scripts.core.train \
    --dataset aliceqg \
    --folder "$OMNILEARN_ROOT" \
    --alice_train_dir "$TRAIN_DIR" \
    --alice_validation_dir "$VALIDATION_DIR" \
    --alice_normalization_file "$NORMALIZATION_FILE" \
    --alice_feature_mode detector16 \
    --lr "$LR" \
    --layer_scale \
    --local \
    --mode classifier \
    --batch "$BATCH" \
    --epoch "$EPOCHS" \
    --warm_epoch "$WARM_EPOCHS" \
    --stop_epoch "$STOP_EPOCHS" \
    --wd "$WD" \
    --drop_probability "$DROP" \
    --nid "$NID" \
    2>&1 | tee "$log_file"
