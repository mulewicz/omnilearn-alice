#!/bin/bash

set -euo pipefail

CLUSTER_HOST="${CLUSTER_HOST:?Set CLUSTER_HOST, for example user@login.cluster.edu}"
CLUSTER_ROOT="${CLUSTER_ROOT:?Set CLUSTER_ROOT, for example /scratch/user/omnilearn-alice}"
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
CHECKPOINT="${CHECKPOINT:-checkpoints/PET_jetclass_8_local_layer_scale_token_baseline_all.weights.h5}"

cd "$REPO_ROOT"

required=(
    "$CHECKPOINT"
    data/qgml_reconstructed_577/validation
    data/qgml_reconstructed_577_balanced/train
)

for path in "${required[@]}"; do
    if [[ ! -e "$path" ]]; then
        echo "Missing required transfer input: $REPO_ROOT/$path" >&2
        exit 2
    fi
done

ssh "$CLUSTER_HOST" "mkdir -p '$CLUSTER_ROOT'"

rsync -aR --info=progress2 \
    README.md \
    requirements.txt \
    scripts \
    "$CHECKPOINT" \
    data/qgml_reconstructed_577/validation \
    data/qgml_reconstructed_577_balanced/train \
    "$CLUSTER_HOST:$CLUSTER_ROOT/"
