#!/bin/bash
# Wait for Stage I FINAL epoch checkpoint, then launch Stage II baseline + optimized.
set -euo pipefail

CKPT_BASE="/home/lihourun/ll/ROT/rot_baseline/output/checkpoints/stage1"
LOG_BASE="/home/lihourun/ll/ROT/rot_baseline/output/logs"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

source /home/lihourun/miniconda3/etc/profile.d/conda.sh
conda activate liang_trial

mkdir -p "$LOG_BASE/stage2_baseline" "$LOG_BASE/stage2_optimized"
mkdir -p "$SCRIPT_DIR/output/checkpoints/stage2_baseline" "$SCRIPT_DIR/output/checkpoints/stage2_optimized"

echo "[$(date)] Waiting for Stage I FINAL checkpoint (checkpoint_epoch_* or best_model)..."

while true; do
    S1_CKPT=""
    if [ -d "$CKPT_BASE/best_model" ]; then
        S1_CKPT="$CKPT_BASE/best_model"
    else
        S1_CKPT=$(ls -td "$CKPT_BASE"/checkpoint_epoch_* 2>/dev/null | head -1 || true)
    fi
    if [ -n "$S1_CKPT" ] && [ -f "$S1_CKPT/projection_head.bin" ]; then
        SIZE1=$(du -s "$S1_CKPT" 2>/dev/null | cut -f1)
        sleep 30
        SIZE2=$(du -s "$S1_CKPT" 2>/dev/null | cut -f1)
        if [ "$SIZE1" = "$SIZE2" ] && [ "$SIZE1" -gt 1000 ]; then
            echo "[$(date)] Stage I checkpoint stable: $S1_CKPT"
            break
        fi
    fi
    sleep 60
done

cd "$SCRIPT_DIR"

echo "[$(date)] Starting Stage II BASELINE on GPU 1,2,3..."
CUDA_VISIBLE_DEVICES=1,2,3 \
MASTER_PORT=29531 MASTER_ADDR=localhost \
NCCL_TIMEOUT=1800 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800 \
deepspeed --master_port=29531 --num_gpus=3 \
  scripts/train.py \
  --config configs/stage2_baseline_config.yaml \
  --dataset gsm8kaug --batch_size 16 --num_epochs 2 --lr 2e-5 \
  --deepspeed_config configs/deepspeed_config.json \
  2>&1 | tee "$LOG_BASE/stage2_baseline/train_$(date +%Y%m%d_%H%M%S).log" &
PID_BASELINE=$!

echo "[$(date)] Starting Stage II OPTIMIZED on GPU 4,5,6..."
CUDA_VISIBLE_DEVICES=4,5,6 \
MASTER_PORT=29532 MASTER_ADDR=localhost \
NCCL_TIMEOUT=1800 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800 \
deepspeed --master_port=29532 --num_gpus=3 \
  scripts/train.py \
  --config configs/stage2_optimized_config.yaml \
  --dataset gsm8kaug --batch_size 12 --num_epochs 2 --lr 2e-5 \
  --deepspeed_config configs/deepspeed_config.json \
  2>&1 | tee "$LOG_BASE/stage2_optimized/train_$(date +%Y%m%d_%H%M%S).log" &
PID_OPTIMIZED=$!

echo "[$(date)] Baseline PID=$PID_BASELINE Optimized PID=$PID_OPTIMIZED"
set +e
wait $PID_BASELINE; EC1=$?
wait $PID_OPTIMIZED; EC2=$?
set -e
echo "[$(date)] Baseline exit=$EC1 Optimized exit=$EC2"
if [ "$EC1" -ne 0 ] || [ "$EC2" -ne 0 ]; then
  echo "[$(date)] ERROR: one or both Stage II runs failed" >&2
  exit 1
fi
echo "[$(date)] All Stage II runs completed successfully."
