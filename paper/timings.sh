#!/usr/bin/env bash
# Timings of Fig. 2 and Table 1 on one machine, strictly sequential so TRF has the CPU to itself.
#
#   bash paper/timings.sh
#
# Writes outputs/timings_final/case<N>/ and copies the timings to paper/timings/ (scripts/export_timings.py).
# Needs the released checkpoints (seed 0) and test sets: pidu-hub download --what models data.
# TRF in use case 2 runs on the SrTiO3 measurements: pidu-hub download --what experimental --usecase 2.
set -euo pipefail
cd "$(dirname "$0")/.."
source paper/common.sh
T=outputs/timings_final

# 1. TRF, use case 2: the 75 measured spectra
export PIDU_USECASE=2 PIDU_CASE_DIR="$PWD/$T/case2"
step "TRF, use case 2, experimental set"
${PYTHON} research/lma/run_all_schemes.py --dataset usecase2/case2_experimental --noise 0.10   # noisy: ±5 %

# 2. TRF, use case 1: the first 128 test spectra
export PIDU_USECASE=1 PIDU_CASE_DIR="$PWD/$T/case1"
step "TRF, use case 1, 128 test spectra"
${PYTHON} research/lma/run_all_schemes.py --dataset usecase1/case1_test_n2_10_nwsn --samples 128 --noise 0.10
for s in baseline noisy random; do
    rm -rf "$T/case1/outputs/loss_lma_$s"
    cp -a "$T/case1/outputs/loss_lma_${s}_n128" "$T/case1/outputs/loss_lma_$s"
done

# 3. networks (GPU): forward-pass timings of the released checkpoints (research.analysis, sheet time_timing_summary).
#    The MAPE columns of that table need the network exports: linked from outputs/case<N>/ when present
#    (paper/train.sh or paper/evaluate.sh), otherwise exported here with paper/evaluate.sh.
for N in 1 2; do
    usecase_settings "$N"
    export PIDU_CASE_DIR="$PWD/$T/case$N"
    mkdir -p "$T/case$N/outputs"
    shopt -s nullglob
    SRC=(outputs/case$N/outputs/loss_{CNN,DU,PIDU}_*_001)
    shopt -u nullglob
    if [ ${#SRC[@]} -gt 0 ]; then
        for d in "${SRC[@]}"; do ln -sfn "$PWD/$d" "$T/case$N/outputs/$(basename "$d")"; done
    else
        bash paper/evaluate.sh "$N"
    fi
    step "Forward-pass timings, use case $N"
    ${PYTHON} -m research.analysis --chapter "case$N" --usecase "$N" --sizes "${DS_SIZES[@]}" \
        --device "$(default_device)" --export --timings
done

${PYTHON} scripts/export_timings.py --run "$T" --out paper/timings
step "Done: paper/timings/"
