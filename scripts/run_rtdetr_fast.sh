#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

dataset="${1:?Usage: $0 <rgbtdroneperson|vtuav> [work_dir]}"
work_dir="${2:-runs/rtdetr_fast_${dataset}_base}"

export PYTHONPATH="$ROOT/vendor/RT-DETR/rtdetr_pytorch:$ROOT:$ROOT/vendor"
exec python -u scripts/train_rtdetr_rgbt.py "$dataset" \
    --work-dir "$work_dir" \
    --batch-size "${BATCH_SIZE:-4}" \
    --patience "${PATIENCE:-10}" \
    --max-epochs "${MAX_EPOCHS:-40}" \
    --score-thr "${SCORE_THR:-0.05}" \
    --fast-v2 \
    --amp
