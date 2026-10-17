#!/bin/bash
set -euo pipefail

export TF_USE_LEGACY_KERAS=1

ROOT="${OMNILEARN_ROOT:-$HOME/OmniLearn}"
LOG_DIR="$ROOT/logs"

mkdir -p "$LOG_DIR"

cd "$ROOT"

BATCH="${BATCH:-16}"
EPOCHS="${EPOCHS:-20}"
LR="${LR:-3e-5}"
WARM_EPOCHS="${WARM_EPOCHS:-3}"
STOP_EPOCHS="${STOP_EPOCHS:-3}"
WD="${WD:-0.1}"

# ------------------------------------------------------------
# Find the fine-tune launcher we used previously.
# Do NOT select this no-PID wrapper itself.
# ------------------------------------------------------------

BASE_RUN=""

CANDIDATES=(
    "$ROOT/scripts/runners/run_training_fine_tune.sh"
    "$ROOT/scripts/runners/run_training_finetune.sh"
    "$ROOT/scripts/runners/run_fine_tune.sh"
    "$ROOT/scripts/runners/run_finetune.sh"
)

for candidate in "${CANDIDATES[@]}"; do
    if [[ -f "$candidate" ]]; then
        BASE_RUN="$candidate"
        break
    fi
done

if [[ -z "$BASE_RUN" ]]; then
    BASE_RUN="$(
        find "$ROOT/scripts/runners" \
            -maxdepth 1 \
            -type f \
            -name '*fine*tune*.sh' \
            ! -name 'run_training_fine_tune_no_pid.sh' \
            | sort \
            | head -n 1
    )"
fi

if [[ -z "$BASE_RUN" ]]; then
    echo "ERROR: could not find previous fine-tune run script."
    echo
    echo "Available training scripts:"
    find "$ROOT/scripts/runners" \
        -maxdepth 1 \
        -type f \
        -name '*.sh' \
        -printf '  %f\n' \
        | sort
    exit 2
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOG_DIR/pythiaqg_fine_tune_NO_PID_${STAMP}.log"

echo "============================================================"
echo " OmniLearn Pythia Q/G — FINE TUNE — STRICT NO PID"
echo "============================================================"
echo "Base launcher : $BASE_RUN"
echo "Batch         : $BATCH"
echo "Epochs        : $EPOCHS"
echo "LR            : $LR"
echo "Warm epochs   : $WARM_EPOCHS"
echo "Stop epochs   : $STOP_EPOCHS"
echo "Weight decay  : $WD"
echo
echo "Constituent features: 7"
echo "Jet features        : 4"
echo "PDG/PID inputs      : NONE"
echo
echo "Log: $LOG"
echo "============================================================"

taskset -c 0-19 \
env \
    BATCH="$BATCH" \
    EPOCHS="$EPOCHS" \
    LR="$LR" \
    WARM_EPOCHS="$WARM_EPOCHS" \
    STOP_EPOCHS="$STOP_EPOCHS" \
    WD="$WD" \
    bash "$BASE_RUN" \
    2>&1 | tee "$LOG"
