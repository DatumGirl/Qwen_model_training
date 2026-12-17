#!/usr/bin/env bash
# LoRA fine-tune of Qwen on an Apple Silicon Mac with MLX. Defaults suit 32 GB RAM or more.
# 8-16 GB: MODEL=mlx-community/Qwen3-1.7B-4bit BATCH=2 LAYERS=8 ITERS=600 N_TRAIN=1200 EXTRA=--grad-checkpoint ./mac_train.sh
# Usage:  ./mac_train.sh            (override any setting with env vars, e.g. ITERS=300 ./mac_train.sh)
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-mlx-community/Qwen3-4B-Instruct-2507-4bit}"
DATA="${DATA:-data}"
ADAPTER="${ADAPTER:-adapters}"
ITERS="${ITERS:-750}"            # 750 iters x batch 8 = two passes over 3,000 examples
BATCH="${BATCH:-8}"
LAYERS="${LAYERS:-16}"           # number of transformer blocks that get LoRA adapters
MAX_SEQ="${MAX_SEQ:-1536}"   # longest example is ~1,150 tokens; mlx-lm truncates the END, i.e. the answer
N_TRAIN="${N_TRAIN:-3000}"
EXTRA="${EXTRA:-}"               # e.g. EXTRA=--grad-checkpoint on low-memory machines

if [ ! -f "$DATA/train.jsonl" ]; then
  python rca_common.py --out "$DATA" --train "$N_TRAIN" --val 300 --test 600
fi

mlx_lm.lora \
  --model "$MODEL" \
  --train \
  --data "$DATA" \
  --mask-prompt \
  --iters "$ITERS" \
  --batch-size "$BATCH" \
  --num-layers "$LAYERS" \
  --learning-rate 1e-4 \
  --max-seq-length "$MAX_SEQ" \
  --steps-per-report 20 \
  --steps-per-eval 100 \
  --val-batches 20 \
  --save-every 200 \
  --adapter-path "$ADAPTER" \
  --seed 7 $EXTRA

echo "Adapter saved to $ADAPTER/. Next: python mac_evaluate.py"
