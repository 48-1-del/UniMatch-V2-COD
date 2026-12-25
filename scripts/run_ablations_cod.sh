#!/bin/bash
# Run the complete Chapter 4 comparison & ablation experiment matrix for a given split.
#
# Usage:
#   bash scripts/run_ablations_cod.sh <NGPUS> <SPLIT> [CONFIG_NAME]
# Example:
#   bash scripts/run_ablations_cod.sh 4 10p cod_dinov2_small

set -euo pipefail

NGPUS=${1:-4}
SPLIT=${2:-10p}
CONFIG_NAME=${3:-cod_dinov2_small}

# 1. Lower bound: Supervised Only (e.g., 10% labeled)
bash scripts/train_cod.sh "${NGPUS}" 29511 supervised "${SPLIT}" "${CONFIG_NAME}" --no-cod-loss

# 2. Classic baseline: FixMatch (EMA Teacher)
bash scripts/train_cod.sh "${NGPUS}" 29512 fixmatch "${SPLIT}" "${CONFIG_NAME}"

# 3. Strong baseline: Vanilla UniMatch-V2 (TPAMI 2025)
bash scripts/train_cod.sh "${NGPUS}" 29513 unimatch_v2 "${SPLIT}" "${CONFIG_NAME}"

# 4. Ablation A (+Loss only): Vanilla DPT + CODStructureLoss
bash scripts/train_cod.sh "${NGPUS}" 29514 unimatch_v2_cod "${SPLIT}" "${CONFIG_NAME}" \
    --no-asdc --no-freq-lka --no-dysample

# 5. Ablation B (+4.2.1 ASDC + Loss): ASDC Bottleneck + CODStructureLoss
bash scripts/train_cod.sh "${NGPUS}" 29515 unimatch_v2_cod "${SPLIT}" "${CONFIG_NAME}" \
    --no-freq-lka --no-dysample

# 6. Ablation C (+4.2.2 Freq-LKA + DySample + Loss): Freq-LKA Decoder + DySample + CODStructureLoss
bash scripts/train_cod.sh "${NGPUS}" 29516 unimatch_v2_cod "${SPLIT}" "${CONFIG_NAME}" \
    --no-asdc

# 7. Full Chapter 4 Method (4.2.1 ASDC + 4.2.2 Freq-LKA & DySample + 4.2.3 CODStructureLoss)
bash scripts/train_cod.sh "${NGPUS}" 29517 unimatch_v2_cod "${SPLIT}" "${CONFIG_NAME}"

