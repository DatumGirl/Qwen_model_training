#!/usr/bin/env bash
# LoRA fine-tune of Qwen on an Apple Silicon Mac with MLX. Defaults are sized for 8 GB RAM.
# Usage:  ./mac_train.sh            (override any setting with env vars, e.g. ITERS=300 ./mac_train.sh)
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-mlx-community/Qwen3-1.7B-4bit}"   # out of memory? try mlx-community/Qwen3-0.6B-4bit
DATA="${DATA:-data}"
ADAPTER="${ADAPTER:-adapters}"
ITERS="${ITERS:-600}"            # 600 iters x batch 2 = one pass over 1,200 examples
BATCH="${BATCH:-2}"              # out of memory? set BATCH=1 and ITERS=1200
LAYERS="${LAYERS:-8}"            # number of transformer blocks that get LoRA adapters
MAX_SEQ="${MAX_SEQ:-1024}"

if [ ! -f "$DATA/train.jsonl" ]; then
  python rca_common.py --out "$DATA" --train 1200 --val 100 --test 280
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
  --grad-checkpoint \
  --adapter-path "$ADAPTER" \
  --seed 7

echo "Adapter saved to $ADAPTER/. Next: python mac_evaluate.py"
