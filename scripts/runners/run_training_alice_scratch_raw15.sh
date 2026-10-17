#!/bin/bash

set -euo pipefail

export TF_USE_LEGACY_KERAS=1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

OMNILEARN_ROOT="${OMNILEARN_ROOT:-$HOME/OmniLearn}"
SPLIT_ROOT="$OMNILEARN_ROOT/data/qgml_finetune/splits"
LOG_DIR="$OMNILEARN_ROOT/logs"
mkdir -p "$LOG_DIR"

BATCH="${BATCH:-256}"
EPOCHS="${EPOCHS:-30}"
LR="${LR:-3e-4}"
WARM_EPOCHS="${WARM_EPOCHS:-3}"
STOP_EPOCHS="${STOP_EPOCHS:-5}"
WD="${WD:-0.1}"
DROP="${DROP:-0.0}"
NID="${NID:-0}"

for split in train validation test; do
    count=$(find "$SPLIT_ROOT/$split" -maxdepth 1 -name '*.npz' -type f | wc -l | tr -d ' ')
    if [[ "$count" -lt 1 ]]; then
        echo "ERROR: no NPZ shards in $SPLIT_ROOT/$split"
        exit 2
    fi
done

echo "============================================================"
echo "OmniLearn ALICE Q/G TRAINING FROM SCRATCH"
echo "============================================================"
echo "  input mode    = detector16 (TPC/TOF + availability masks)"
echo "  initialization= random"
echo "  batch         = $BATCH"
echo "  epochs        = $EPOCHS"
echo "  lr            = $LR"
echo "  dropout       = $DROP"
echo "  GPU           = $CUDA_VISIBLE_DEVICES"

cd "$OMNILEARN_ROOT"
python -m scripts.alice.validate_alice_npz

timestamp=$(date +%Y%m%d_%H%M%S)
log_file="$LOG_DIR/aliceqg_raw15_scratch_${timestamp}.log"

cd "$OMNILEARN_ROOT"
python -u -m scripts.core.train \
    --dataset aliceqg \
    --folder "$OMNILEARN_ROOT" \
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
