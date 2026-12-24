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
bash scripts/train_cod.sh "${NGPUS}" 29511 supervised "${SPLIT}" "${CONFIG_NAME}"

# 2. Classic baseline: FixMatch (EMA Teacher)
bash scripts/train_cod.sh "${NGPUS}" 29512 fixmatch "${SPLIT}" "${CONFIG_NAME}"

# 3. Strong baseline: Vanilla UniMatch-V2 (TPAMI 2025)
bash scripts/train_cod.sh "${NGPUS}" 29513 unimatch_v2 "${SPLIT}" "${CONFIG_NAME}"

# 4. Ablation A: + Module 1 (Dual-Branch COD Structure & Boundary Supervision)
bash scripts/train_cod.sh "${NGPUS}" 29514 unimatch_v2_cod "${SPLIT}" "${CONFIG_NAME}" \
    --no-flip-purify --no-agree-thresh --no-mutual-consist

# 5. Ablation B: + Module 1 + Module 2 (Flip-Equivariant Purifier + Agreement Gating)
bash scripts/train_cod.sh "${NGPUS}" 29515 unimatch_v2_cod "${SPLIT}" "${CONFIG_NAME}" \
    --no-mutual-consist

# 6. Full Method: + Module 1 + Module 2 + Module 3 (Complementary Mutual JS Consistency)
bash scripts/train_cod.sh "${NGPUS}" 29516 unimatch_v2_cod "${SPLIT}" "${CONFIG_NAME}"
