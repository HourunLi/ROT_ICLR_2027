#!/bin/bash
# Stage 3: rollout alignment (ROTAlignmentLoss with rollout_alignment_weight > 0)
set -euo pipefail
cd "$(dirname "$0")"
source /home/lihourun/miniconda3/etc/profile.d/conda.sh
conda activate liang_trial

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1,2,3}
export MASTER_ADDR=${MASTER_ADDR:-localhost}
export MASTER_PORT=${MASTER_PORT:-29533}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-1800}
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}

mkdir -p output/logs/stage3 output/checkpoints/stage3
LOG="output/logs/stage3/train_$(date +%Y%m%d_%H%M%S).log"

echo "[$(date)] Stage3 GPUs=$CUDA_VISIBLE_DEVICES -> $LOG"
deepspeed --include localhost:1,2,3 --master_port="$MASTER_PORT" \
  scripts/train.py \
  --config configs/stage3_config_qwen3vl_4b.yaml \
  --dataset gsm8kaug \
  --batch_size 8 \
  --num_epochs 1 \
  --lr 5e-6 \
  --deepspeed_config configs/deepspeed_config.json \
  2>&1 | tee "$LOG"
