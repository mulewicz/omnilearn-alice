#!/bin/bash

set -euo pipefail

export TF_USE_LEGACY_KERAS=1

OMNILEARN_ROOT="${OMNILEARN_ROOT:-$HOME/OmniLearn}"

DATA_ROOT="${DATA_ROOT:-$OMNILEARN_ROOT/data}"
DATA_DIR="$DATA_ROOT/datasets"

LOG_DIR="$OMNILEARN_ROOT/logs"

mkdir -p "$LOG_DIR"


# ============================================================
# HYPERPARAMETERS
# ============================================================

BATCH="${BATCH:-16}"
EPOCHS="${EPOCHS:-20}"
LR="${LR:-3e-5}"

WARM_EPOCHS="${WARM_EPOCHS:-3}"
STOP_EPOCHS="${STOP_EPOCHS:-3}"
WD="${WD:-0.1}"


# ============================================================
# COUNT QG FILES
# ============================================================

NFILES=$(
    find "$DATA_DIR" \
        -maxdepth 1 \
        -type f \
        -name 'QG_jets*.npz' \
        | wc -l \
        | tr -d ' '
)


# ============================================================
# INFORMATION
# ============================================================

echo "============================================================"
echo "OmniLearn Pythia Q/G TRAINING FROM SCRATCH"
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
echo "  fine_tune     = NO"
echo "  initialization= RANDOM"
echo "  batch         = $BATCH"
echo "  epochs        = $EPOCHS"
echo "  lr            = $LR"
echo "  warm epochs   = $WARM_EPOCHS"
echo "  early stop    = $STOP_EPOCHS"
echo "  weight decay  = $WD"

echo


# ============================================================
# DATA CHECK
# ============================================================

if [[ "$NFILES" -lt 20 ]]; then

    echo
    echo "ERROR:"
    echo "Expected at least 20 QG NPZ files in:"
    echo "  $DATA_DIR"
    echo
    echo "Found:"
    echo "  $NFILES"

    exit 2
fi


# ============================================================
# LOG FILE
# ============================================================

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

LOG_FILE="$LOG_DIR/pythiaqg_scratch_${TIMESTAMP}.log"


echo
echo "LOG:"
echo "  $LOG_FILE"

echo
echo "============================================================"
echo


# ============================================================
# TRAINING
# ============================================================

cd "$OMNILEARN_ROOT"

python -u -m scripts.core.train \
    --dataset pythiaqg \
    --folder "$DATA_ROOT" \
    --lr "$LR" \
    --layer_scale \
    --local \
    --mode classifier \
    --batch "$BATCH" \
    --epoch "$EPOCHS" \
    --warm_epoch "$WARM_EPOCHS" \
    --stop_epoch "$STOP_EPOCHS" \
    --wd "$WD" \
    2>&1 | tee "$LOG_FILE"
