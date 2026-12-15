#!/usr/bin/env bash
# Copyright (c) 2026-2027 zh
# 内容：后台微调 3700，训练完成后逐个对照原版 ONNX。每次新建目录，保留已有模型。
# 用法：bash tools/urdf4_amp/run_refined.sh [追加轮数] [分方向续训检查点]
set -euo pipefail
cd "$(dirname "$0")/../.."
updates=${1-4000}
resume=()
inputs=(logs/urdf4_line_20261213/model_{3700,2100}.pt)
if (( $# == 2 )); then
    inputs=("$2")
    resume=(--resume-blind "$2")
fi
baseline="$HOME/gym/artifacts/urdf4_blind_13250_20261212/coord/line_1213/select_01/3700/bundle"
python="$HOME/gym/unitree-rl/bin/python"
if (( $# > 2 )) || [[ ! $updates =~ ^[1-9][0-9]*$ ]]; then
    echo 'Usage: bash tools/urdf4_amp/run_refined.sh [updates] [checkpoint]' >&2
    exit 2
fi
for file in "$python" "${inputs[@]}" "$baseline/student.onnx" "$baseline/model_contract.json"; do
    if [[ ! -r "$file" ]]; then
        echo "Cannot read $file" >&2
        exit 1
    fi
done
out=$(mktemp -d "$PWD/logs/refined3700_$(date +%Y%m%d_%H%M%S)_XXXXXX")
echo "Run directory: $out"
systemd-run --user --collect --unit=urdf4-refine3700 --working-directory="$PWD" \
    --property="StandardOutput=append:$out/run.log" --property=StandardError=inherit \
    --setenv="PATH=$HOME/gym/unitree-rl/bin:/usr/local/bin:/usr/bin:/bin" \
    --setenv="PYTHONPATH=$PWD/unitree_rl_gym:$PWD/rsl_rl:$PWD/mujoko/urdf4_amp" \
    --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
    /bin/bash -euc '
        python=$1
        out=$2
        updates=$3
        baseline=$4
        shift 4
        "$python" -u tools/urdf4_amp/train_blind.py --directional "$@" \
            --output "$out/train" --max_iterations "$updates" --seed 1 --num_envs 2048 \
            --sim_device cuda:0 --rl_device cuda:0 --pipeline gpu
        # 把续训起点列入同一组评测，避免末轮退步时丢掉已有候选。
        if (( $# )); then
            cp --no-clobber -- "$2" "$out/train/"
        fi
        "$python" -u tools/urdf4_amp/select_refined.py --run "$out/train" \
            --baseline-bundle "$baseline" --output "$out/eval"
    ' refine "$python" "$out" "$updates" "$baseline" "${resume[@]}"
