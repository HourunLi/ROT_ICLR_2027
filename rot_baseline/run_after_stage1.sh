#!/bin/bash
# 等 Stage I 出 checkpoint 后，并行启动：
#   - Stage II baseline（卡 1,2，纯 RoT，无 ROTAlignmentLoss）
#   - Stage II 优化版（卡 3,4,5，RoT + ROTAlignmentLoss）

set -e

CKPT_BASE="/home/lihourun/ll/ROT/rot_baseline/output/checkpoints/stage1"
LOG_BASE="/home/lihourun/ll/ROT/rot_baseline/output/logs"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

source /home/lihourun/miniconda3/etc/profile.d/conda.sh
conda activate liang_trial

mkdir -p "$LOG_BASE/stage2_baseline" "$LOG_BASE/stage2_optimized"
mkdir -p output/checkpoints/stage2_baseline output/checkpoints/stage2_optimized

echo "[$(date)] Waiting for Stage I checkpoint..."

# 等 Stage I 最终 checkpoint（epoch 结束才有 checkpoint_epoch_*）
while true; do
    S1_CKPT=$(ls -td "$CKPT_BASE"/checkpoint_* 2>/dev/null | head -1)
    if [ -n "$S1_CKPT" ]; then
        # 等文件写完稳定（30秒无变化）
        SIZE1=$(du -s "$S1_CKPT" 2>/dev/null | cut -f1)
        sleep 30
        SIZE2=$(du -s "$S1_CKPT" 2>/dev/null | cut -f1)
        if [ "$SIZE1" = "$SIZE2" ] && [ "$SIZE1" -gt 1000000 ]; then
            echo "[$(date)] Stage I checkpoint stable: $S1_CKPT"
            break
        fi
    fi
    sleep 60
done

cd "$SCRIPT_DIR"

# ── Stage II Baseline（卡 1,2，no ROTAlignmentLoss）────────────────────────
echo "[$(date)] Starting Stage II BASELINE on GPU 1,2..."
CUDA_VISIBLE_DEVICES=1,2 \
MASTER_PORT=29531 \
MASTER_ADDR=localhost \
NCCL_TIMEOUT=1800 \
TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800 \
deepspeed --master_port=29531 --num_gpus=2 \
  scripts/train.py \
  --config  configs/stage2_baseline_config.yaml \
  --dataset gsm8kaug \
  --batch_size 16 \
  --num_epochs 2 \
  --lr 2e-5 \
  --deepspeed_config configs/deepspeed_config.json \
  2>&1 | tee "$LOG_BASE/stage2_baseline/train_$(date +%Y%m%d_%H%M%S).log" &

PID_BASELINE=$!
echo "[$(date)] Stage II Baseline PID: $PID_BASELINE"

# ── Stage II Optimized（卡 3,4,5，with ROTAlignmentLoss）──────────────────
echo "[$(date)] Starting Stage II OPTIMIZED on GPU 3,4,5..."
CUDA_VISIBLE_DEVICES=3,4,5 \
MASTER_PORT=29532 \
MASTER_ADDR=localhost \
NCCL_TIMEOUT=1800 \
TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800 \
deepspeed --master_port=29532 --num_gpus=3 \
  scripts/train.py \
  --config  configs/stage2_optimized_config.yaml \
  --dataset gsm8kaug \
  --batch_size 12 \
  --num_epochs 2 \
  --lr 2e-5 \
  --deepspeed_config configs/deepspeed_config.json \
  2>&1 | tee "$LOG_BASE/stage2_optimized/train_$(date +%Y%m%d_%H%M%S).log" &

PID_OPTIMIZED=$!
echo "[$(date)] Stage II Optimized PID: $PID_OPTIMIZED"

echo "[$(date)] Both Stage II runs started. Waiting for completion..."
wait $PID_BASELINE && echo "[$(date)] Baseline done." &
wait $PID_OPTIMIZED && echo "[$(date)] Optimized done." &
wait

echo "[$(date)] All Stage II runs complete."
echo "Results:"
echo "  Baseline:  $LOG_BASE/stage2_baseline/"
echo "  Optimized: $LOG_BASE/stage2_optimized/"
