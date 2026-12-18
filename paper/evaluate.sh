#!/usr/bin/env bash
# Export the val/test predictions of the checkpoints in models/usecase<N>/ on your own device.
#
#   bash paper/evaluate.sh 1 [--device cpu]
#
# Writes outputs/case<N>/outputs/loss_<TYPE>_<i>_001/ (final model main/<TYPE>-seed<i>.pt) and, for the best-validation
# checkpoints main/<TYPE>-seed<i>-best.pt, loss_<TYPE>_<i>_best_001/, as paper/train.sh does after training.
# Needs the checkpoints and test sets: pidu-hub download --what models data --usecase <N>.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

USECASE="${1:?usage: bash paper/evaluate.sh <1|2> [--device DEV]}"
DEVICE="$(default_device)"
[ "${2:-}" = --device ] && DEVICE="${3:?--device needs a value}"
[ "${DEVICE}" = cuda ] && DEVICE=cuda:0   # the datasets are placed on this exact device
usecase_settings "${USECASE}"

LOGS="${CASE_DIR}/logs"
mkdir -p "${LOGS}"
shopt -s nullglob
for PT in models/usecase${USECASE}/main/{CNN,DU,PIDU}-seed*.pt; do
    NAME="$(basename "${PT}" .pt)"   # <TYPE>-seed<i> or <TYPE>-seed<i>-best
    CKPT=last; BEST=""
    [ "${NAME%-best}" != "${NAME}" ] && CKPT=best && BEST="_best" && NAME="${NAME%-best}"
    MODEL="${NAME%%-*}"
    I="${NAME##*-seed}"
    step "${PT} (${DEVICE}) -> ${LOGS}/evaluate_${MODEL}_${I}${BEST}.log"
    ${PYTHON} -m pidu.train --evaluate --checkpoint "${CKPT}" --config "configs/case${USECASE}.yaml" --sm \
        --device "${DEVICE}" --usecase "${USECASE}" --model "${MODEL}" \
        --output-name "loss_${MODEL}_${I}${BEST}" --trail-id "${TRAIL}" --model-id "${I}" --seed "$((1000 * TRAIL + I))" > "${LOGS}/evaluate_${MODEL}_${I}${BEST}.log" 2>&1
    FOUND=1
done
[ -n "${FOUND:-}" ] || { echo "No checkpoints in models/usecase${USECASE}/ (pidu-hub download --what models)" >&2; exit 1; }
