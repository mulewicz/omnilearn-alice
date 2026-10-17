#!/bin/bash

set -euo pipefail

export TF_USE_LEGACY_KERAS=1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

OMNILEARN_ROOT="${OMNILEARN_ROOT:-$HOME/OmniLearn-Alice}"

SPLIT_ROOT="$OMNILEARN_ROOT/data/qgml_finetune/splits"
TRAIN_DIR="$SPLIT_ROOT/train"
VAL_DIR="$SPLIT_ROOT/validation"
TEST_DIR="$SPLIT_ROOT/test"

LOG_DIR="$OMNILEARN_ROOT/logs"

mkdir -p "$LOG_DIR"

# Match the established ALICE fine-tuning configuration.
# Override only when a cluster allocation has less GPU memory:
#   BATCH=128 bash scripts/runners/run_training_alice_fine_tune.sh
BATCH="${BATCH:-256}"

EPOCHS="${EPOCHS:-20}"
LR="${LR:-3e-5}"

# PET body learns 10x slower than fresh classifier head.
LR_FACTOR="${LR_FACTOR:-10}"

WARM_EPOCHS="${WARM_EPOCHS:-3}"
STOP_EPOCHS="${STOP_EPOCHS:-3}"
WD="${WD:-0.1}"
DROP="${DROP:-0.0}"
BALANCE="${BALANCE:-0}"

NID="${NID:-0}"


count_npz() {
    find "$1" \
        -maxdepth 1 \
        -type f \
        -name '*.npz' \
        | wc -l \
        | tr -d ' '
}


NTRAIN=$(count_npz "$TRAIN_DIR")
NVAL=$(count_npz "$VAL_DIR")
NTEST=$(count_npz "$TEST_DIR")


echo "============================================================"
echo "OmniLearn ALICE Q/G FINE-TUNING"
echo "============================================================"

echo
echo "DATA:"
echo "  train      = $TRAIN_DIR"
echo "  validation = $VAL_DIR"
echo "  test       = $TEST_DIR"

echo
echo "NPZ shards:"
echo "  train      = $NTRAIN"
echo "  validation = $NVAL"
echo "  test       = $NTEST"


if [[ "$NTRAIN" -lt 1 ]]; then
    echo "ERROR: no train NPZ files"
    exit 2
fi

if [[ "$NVAL" -lt 1 ]]; then
    echo "ERROR: no validation NPZ files"
    exit 2
fi

if [[ "$NTEST" -lt 1 ]]; then
    echo "ERROR: no test NPZ files"
    exit 2
fi


PRETRAINED="$OMNILEARN_ROOT/checkpoints/PET_jetclass_8_local_layer_scale_token_baseline_all.weights.h5"

if [[ ! -f "$PRETRAINED" ]]; then

    echo
    echo "ERROR: pretrained JetClass checkpoint not found:"
    echo "  $PRETRAINED"

    exit 3
fi


echo
echo "Pretrained checkpoint:"
echo "  $PRETRAINED"

echo
echo "Configuration:"
echo "  dataset       = aliceqg"
echo "  mode          = classifier"
echo "  fine tune     = YES"
echo "  particles     = 150"
echo "  batch         = $BATCH"
echo "  epochs        = $EPOCHS"
echo "  head LR       = $LR"
echo "  body LR factor= $LR_FACTOR"
echo "  warm epochs   = $WARM_EPOCHS"
echo "  early stop    = $STOP_EPOCHS"
echo "  weight decay  = $WD"
echo "  dropout       = $DROP"
echo "  train balance = $BALANCE (1 enables 1:1 quark/gluon)"
echo "  GPU           = $CUDA_VISIBLE_DEVICES"

echo
echo "============================================================"
echo "PRE-FLIGHT DATA VALIDATION"
echo "============================================================"

cd "$OMNILEARN_ROOT"
python -m scripts.alice.validate_alice_npz


TIMESTAMP=$(date +%Y%m%d_%H%M%S)

LOG_FILE="$LOG_DIR/aliceqg_finetune_${TIMESTAMP}.log"

echo
echo "============================================================"
echo "STARTING TRAINING"
echo "============================================================"

echo
echo "Log:"
echo "  $LOG_FILE"

echo

cd "$OMNILEARN_ROOT"

BALANCE_ARGS=()
if [[ "$BALANCE" == "1" ]]; then
    BALANCE_ARGS+=(--alice_balance_classes)
fi


python -u -m scripts.core.train \
    --dataset aliceqg \
    --folder "$OMNILEARN_ROOT" \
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
    "${BALANCE_ARGS[@]}" \
    --nid "$NID" \
    2>&1 | tee "$LOG_FILE"
