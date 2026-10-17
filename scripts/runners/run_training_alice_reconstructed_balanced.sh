#!/bin/bash

set -euo pipefail

export TF_USE_LEGACY_KERAS=1
export TF_FORCE_GPU_ALLOW_GROWTH=true

OMNILEARN_ROOT="${OMNILEARN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
TRAIN_DIR="${TRAIN_DIR:-$OMNILEARN_ROOT/data/qgml_reconstructed_577_balanced/train}"
VALIDATION_DIR="${VALIDATION_DIR:-$OMNILEARN_ROOT/data/qgml_reconstructed_577/validation}"
PRETRAINED="${PRETRAINED:-$OMNILEARN_ROOT/checkpoints/PET_jetclass_8_local_layer_scale_token_baseline_all.weights.h5}"
LOG_DIR="${LOG_DIR:-$OMNILEARN_ROOT/logs}"
NORMALIZATION_FILE="${NORMALIZATION_FILE:-$OMNILEARN_ROOT/data/qgml_reconstructed_577_balanced/alice_normalization.npz}"

BATCH="${BATCH:-256}"
EPOCHS="${EPOCHS:-20}"
LR="${LR:-3e-5}"
LR_FACTOR="${LR_FACTOR:-10}"
WARM_EPOCHS="${WARM_EPOCHS:-3}"
STOP_EPOCHS="${STOP_EPOCHS:-3}"
WD="${WD:-0.1}"
DROP="${DROP:-0.0}"
NID="${NID:-577}"

for directory in "$TRAIN_DIR" "$VALIDATION_DIR"; do
    if [[ ! -d "$directory" ]] || ! find "$directory" -maxdepth 1 -name '*.npz' -print -quit | grep -q .; then
        echo "Missing NPZ shards: $directory" >&2
        exit 2
    fi
done

if [[ ! -f "$PRETRAINED" ]]; then
    echo "Missing pretrained checkpoint: $PRETRAINED" >&2
    exit 3
fi

mkdir -p "$LOG_DIR"

cd "$OMNILEARN_ROOT"

if [[ ! -f "$NORMALIZATION_FILE" ]]; then
    python -m scripts.alice.compute_alice_normalization \
        --train-dir "$TRAIN_DIR" \
        --output "$NORMALIZATION_FILE"
fi

timestamp=$(date +%Y%m%d_%H%M%S)
log_file="$LOG_DIR/alice_reconstructed_balanced_finetune_${timestamp}.log"

echo "train=$TRAIN_DIR"
echo "validation=$VALIDATION_DIR"
echo "pretrained=$PRETRAINED"
echo "normalization=$NORMALIZATION_FILE"
echo "log=$log_file"

python -u -m scripts.core.train \
    --dataset aliceqg \
    --folder "$OMNILEARN_ROOT" \
    --alice_train_dir "$TRAIN_DIR" \
    --alice_validation_dir "$VALIDATION_DIR" \
    --alice_normalization_file "$NORMALIZATION_FILE" \
    --alice_feature_mode forcedpid10 \
    --lr "$LR" \
    --lr_factor "$LR_FACTOR" \
    --layer_scale \
    --local \
    --mode classifier \
    --fine_tune \
    --batch "$BATCH" \
    --epoch "$EPOCHS" \
    --warm_epoch "$WARM_EPOCHS" \
    --stop_epoch "$STOP_EPOCHS" \
    --wd "$WD" \
    --drop_probability "$DROP" \
    --nid "$NID" \
    2>&1 | tee "$log_file"
