#!/bin/bash
set -euo pipefail
cd /home/lihourun/ll/ROT/rot_baseline
source /home/lihourun/miniconda3/etc/profile.d/conda.sh
conda activate liang_trial

export CUDA_VISIBLE_DEVICES=4,5,6
export MASTER_ADDR=localhost
export MASTER_PORT=29532
export NCCL_TIMEOUT=1800
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800

mkdir -p output/logs/stage2_optimized output/checkpoints/stage2_optimized
LOG="output/logs/stage2_optimized/train_$(date +%Y%m%d_%H%M%S).log"
echo "[$(date)] Stage2 OPTIMIZED GPUs=$CUDA_VISIBLE_DEVICES -> $LOG"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
deepspeed --include localhost:4,5,6 --master_port=29532 \
  scripts/train.py \
  --config configs/stage2_optimized_config.yaml \
  --dataset gsm8kaug \
  --batch_size 4 \
  --num_epochs 2 \
  --lr 2e-5 \
  --deepspeed_config configs/deepspeed_config.json \
  2>&1 | tee "$LOG"
