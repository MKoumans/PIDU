#!/usr/bin/env bash
# Tables and figure data of one use case, from the checkpoints, run exports and LMA results.
#
#   bash paper/figures.sh 1 [--device cpu] [--execute]
#
# Writes outputs/case<N>/figures/ (see docs/reproduce.md#outputs).
# Inference times are not measured: Fig. 2 and Table S4 use the paper's timings in paper/timings/
# (scripts/collect_figure_summary.py). --execute also times all methods on this machine
# (usecase<N>_timings_table.tex); paper/timings.sh is the full timing run.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

USAGE="usage: bash paper/figures.sh <1|2> [--device DEV] [--execute]"
USECASE="${1:?${USAGE}}"
shift
DEVICE="$(default_device)"
TIMINGS=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --device) DEVICE="${2:?--device needs a value}"; shift ;;
        --execute) TIMINGS=--timings ;;
        *) echo "Unknown argument: $1 (${USAGE})" >&2; exit 2 ;;
    esac
    shift
done
usecase_settings "${USECASE}"

step "Tables and figures, use case ${USECASE} (${DEVICE}${TIMINGS:+, with timings on this machine})"
${PYTHON} -m research.analysis --chapter "case${USECASE}" --usecase "${USECASE}" \
    --sizes "${DS_SIZES[@]}" --device "${DEVICE}" --export ${TIMINGS}
${PYTHON} -m research.analysis.loss_comparison --usecase "${USECASE}"

# Supplementary figures (data for Origin as xlsx/csv next to each figure)
CKPT="$(${PYTHON} -c "from pidu.hub import RELEASED_CHECKPOINT; print(RELEASED_CHECKPOINT[${USECASE}])")"
step "Error distributions, use case ${USECASE} (${CKPT} checkpoints)"
${PYTHON} -m research.analysis.error_distributions --usecase "${USECASE}" --checkpoint "${CKPT}"
${PYTHON} -m research.analysis.error_distributions --usecase "${USECASE}" --checkpoint "${CKPT}" --methods 'TRF (noisy ±5%)' CNN DU PIDU
if [ "${USECASE}" = 2 ]; then
    step "Case 2: experimental comparison, parameter tracking, noise ablation"
    ${PYTHON} -m research.analysis.fig_case2_exp --checkpoint "${CKPT}"
    ${PYTHON} -m research.analysis.fig_case2_exp --panel-b checkpoint
    ${PYTHON} -m research.analysis.tracking_case2 --checkpoint "${CKPT}"
    ${PYTHON} -m research.analysis.noise_ablation
fi
# figures over both use cases, once both TRF runs and p_init data exist (research/lma/visualise_p_init.py)
if ls outputs/case1/figures/p_init_deviation_pairs.csv outputs/case2/figures/p_init_deviation_pairs.csv > /dev/null 2>&1; then
    step "TRF initialisations (Fig. S9), initial spread and initial against fitted"
    ${PYTHON} scripts/figure_p_init.py
    ${PYTHON} -m research.analysis.init_spread
    ${PYTHON} -m research.analysis.trf_init_vs_final
else
    step "NOT BUILT: Fig. S9 (TRF initialisations) needs outputs/case{1,2}/figures/p_init_deviation_pairs.csv; see 'Supplementary figures (optional)' in docs/reproduce.md"
fi
# MAPE per seed of both use cases, once both have their runs and TRF results
if [ "${USECASE}" = 2 ] && ls outputs/case1/outputs/loss_lma_noisy10 > /dev/null 2>&1; then
    step "MAPE per seed, both use cases"
    ${PYTHON} -m research.analysis.fig_mape_seeds
elif [ "${USECASE}" = 2 ]; then
    step "NOT BUILT: Fig. S10 (MAPE per seed) needs the use case 1 TRF runs: python -m pidu.hub download --what lma --usecase 1"
fi
