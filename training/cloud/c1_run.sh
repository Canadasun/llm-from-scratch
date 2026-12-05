#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "usage: DATA_DIR=... DATA_SHA=... OUT_DIR=... $0 [benchmark|train]" >&2
  exit 2
}

MODE="${1:-train}"
: "${DATA_DIR:?}" "${DATA_SHA:?}" "${OUT_DIR:?}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PYTHON:-python3}"
mkdir -p "$OUT_DIR"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee "$OUT_DIR/gpu.txt"
"$PY" -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda)" | tee -a "$OUT_DIR/gpu.txt"
git -C "$REPO" rev-parse HEAD > "$OUT_DIR/code-commit.txt"

ARGS=(--data-dir "$DATA_DIR" --expect-data-sha256 "$DATA_SHA" --out-dir "$OUT_DIR"
      --device cuda --strict-updates --checkpoint-minutes 30 --log-interval 10)
[[ "${NO_COMPILE:-0}" == "1" ]] || ARGS+=(--compile)

case "$MODE" in
  benchmark)
    ARGS+=(--preset gpu_350m --stop-at-step "${BENCH_STEPS:-60}" --eval-interval 100000)
    ;;
  train)
    if [[ -f "$OUT_DIR/ckpt.pt" ]]; then
      ARGS+=(--resume "$OUT_DIR/ckpt.pt" --skip-shard-hash)
    else
      ARGS+=(--preset gpu_350m)
    fi
    ;;
  *) usage ;;
esac

cd "$REPO"
"$PY" train.py "${ARGS[@]}" 2>&1 | tee -a "$OUT_DIR/run.log"
"$PY" -m training.cloud.c1_projection "$OUT_DIR/train_log.jsonl" | tee "$OUT_DIR/projection.json"
