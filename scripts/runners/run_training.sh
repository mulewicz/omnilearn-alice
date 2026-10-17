#!/bin/bash

set -euo pipefail
export TF_USE_LEGACY_KERAS=1

OMNILEARN_ROOT="${OMNILEARN_ROOT:-$HOME/OmniLearn}"

DATA_ROOT="${DATA_ROOT:-$OMNILEARN_ROOT/data}"
DATA_DIR="$DATA_ROOT/datasets"

LOG_DIR="$OMNILEARN_ROOT/logs"

mkdir -p "$LOG_DIR"

BATCH="${BATCH:-256}"
EPOCHS="${EPOCHS:-20}"
LR="${LR:-3e-5}"

WARM_EPOCHS="${WARM_EPOCHS:-3}"
STOP_EPOCHS="${STOP_EPOCHS:-3}"
WD="${WD:-0.1}"

NFILES=$(
    find "$DATA_DIR" \
        -maxdepth 1 \
        -type f \
        -name 'QG_jets*.npz' \
        | wc -l \
        | tr -d ' '
)


echo "============================================================"
echo "OmniLearn Pythia Q/G FINE-TUNING"
echo "============================================================"

echo
echo "DATA:"
echo "  $DATA_DIR"

echo
echo "QG NPZ files:"
echo "  $NFILES"

echo
echo "Configuration:"
echo "  mode          = classifier"
echo "  fine_tune     = YES"
echo "  batch         = $BATCH"
echo "  epochs        = $EPOCHS"
echo "  lr            = $LR"
echo "  warm epochs   = $WARM_EPOCHS"
echo "  early stop    = $STOP_EPOCHS"
echo "  weight decay  = $WD"

echo


if [[ "$NFILES" -lt 20 ]]; then

    echo "ERROR:"
    echo "Expected 20 QG_jets*.npz files."
    echo "Found: $NFILES"

    exit 2
fi

echo "Searching for pretrained JetClass checkpoint..."

PRETRAINED="$DATA_ROOT/checkpoints/PET_jetclass_8_local_layer_scale_token_baseline_all.weights.h5"

if [[ ! -e "$PRETRAINED" ]]; then
    echo
    echo "ERROR:"
    echo "Pretrained OmniLearn checkpoint not found:"
    echo "  $PRETRAINED"
    exit 3
fi

if [[ -z "$PRETRAINED" ]]; then

    echo
    echo "ERROR:"
    echo "Pretrained JetClass OmniLearn checkpoint not found in:"
    echo "  $DATA_ROOT/checkpoints"
    echo
    echo "Fine-tuning should not start without pretrained weights."

    exit 3
fi


echo
echo "Pretrained checkpoint:"
echo "  $PRETRAINED"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

LOG_FILE="$LOG_DIR/pythiaqg_finetune_${TIMESTAMP}.log"


echo
echo "LOG:"
echo "  $LOG_FILE"

echo
echo "============================================================"

cd "$OMNILEARN_ROOT"

python -u -m scripts.core.train \
    --dataset pythiaqg \
    --folder "$DATA_ROOT" \
    --lr "$LR" \
    --layer_scale \
    --local \
    --mode classifier \
    --fine_tune \
    --batch "$BATCH" \
    --epoch "$EPOCHS" \
    --warm_epoch "$WARM_EPOCHS" \
    --stop_epoch "$STOP_EPOCHS" \
    --wd "$WD" \
    2>&1 | tee "$LOG_FILE"
