#!/bin/bash
# Multi-GPU DDP training launcher for Semi-Supervised COD (UniMatch-V2-COD)
#
# Usage:
#   bash scripts/train_cod.sh <NGPUS> <PORT> [METHOD] [SPLIT] [CONFIG_NAME] [EXTRA_ARGS...]
#
# Examples:
#   bash scripts/train_cod.sh 4 29501 unimatch_v2_cod 10p cod_dinov2_small
#   bash scripts/train_cod.sh 2 29502 unimatch_v2     10p cod_dinov2_small
#   bash scripts/train_cod.sh 4 29503 fixmatch        10p cod_dinov2_small
#   bash scripts/train_cod.sh 4 29504 supervised      10p cod_dinov2_small
#   bash scripts/train_cod.sh 4 29505 unimatch_v2_cod 20p cod_dinov2_base --no-proto-contrast

set -euo pipefail

NGPUS=${1:-2}
PORT=${2:-29501}
METHOD=${3:-unimatch_v2_cod}
SPLIT=${4:-10p}
CONFIG_NAME=${5:-cod_dinov2_small}
shift $(( $# >= 5 ? 5 : $# )) || true
EXTRA_ARGS=("$@")

CONFIG="configs/${CONFIG_NAME}.yaml"
LABELED_ID="splits/cod/${SPLIT}/labeled.txt"
UNLABELED_ID="splits/cod/${SPLIT}/unlabeled.txt"
VAL_ID="splits/cod/val.txt"

EXP_TAG="${CONFIG_NAME}"
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
    CLEAN_EXTRA=$(echo "${EXTRA_ARGS[*]}" | tr ' ' '_' | tr -cd '[:alnum:]_-')
    EXP_TAG="${EXP_TAG}_${CLEAN_EXTRA}"
fi

SAVE_PATH="exp/cod/${METHOD}/${EXP_TAG}/${SPLIT}"
mkdir -p "${SAVE_PATH}"

CMD=(
    torchrun
    --nproc_per_node="${NGPUS}"
    --master_addr=localhost
    --master_port="${PORT}"
    train_cod.py
    --method "${METHOD}"
    --config "${CONFIG}"
    --labeled-id-path "${LABELED_ID}"
    --val-id-path "${VAL_ID}"
    --save-path "${SAVE_PATH}"
)

if [ "${METHOD}" != "supervised" ]; then
    CMD+=(--unlabeled-id-path "${UNLABELED_ID}")
fi

if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

echo "[INFO] Running: ${CMD[*]}"
"${CMD[@]}" 2>&1 | tee "${SAVE_PATH}/train.log"
