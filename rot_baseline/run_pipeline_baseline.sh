#!/bin/bash
# 完整 baseline 流水线：Stage 1 → Stage 2
# Stage 1: 训练 projection head（纯 RoT，无创新点）
# Stage 2: 训练 LLM LoRA（纯 RoT，无创新点）
# 运行方式：在 tmux 里执行本脚本，全程无人值守

set -e

cd "$(dirname "$0")"
source /home/lihourun/miniconda3/etc/profile.d/conda.sh
conda activate liang_trial

export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6
export MASTER_ADDR=localhost
export NCCL_TIMEOUT=1800
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800

mkdir -p output/logs/stage1 output/logs/stage2
mkdir -p output/checkpoints/stage1 output/checkpoints/stage2

echo "========================================"
echo "BASELINE PIPELINE START: $(date)"
echo "========================================"

# ── Stage 1 ──────────────────────────────────
echo ""
echo "[Stage 1] Training projection head..."
echo "Started: $(date)"

export MASTER_PORT=29530
deepspeed --master_port=$MASTER_PORT \
  scripts/train.py \
  --config  configs/stage1_config_qwen3vl_4b.yaml \
  --dataset gsm8kaug \
  --batch_size 16 \
  --num_epochs 2 \
  --lr 2e-5 \
  --deepspeed_config configs/deepspeed_config.json \
  2>&1 | tee output/logs/stage1/train_$(date +%Y%m%d_%H%M%S).log

echo "[Stage 1] Done: $(date)"

# 找最新的 Stage 1 checkpoint
S1_CKPT=$(ls -td output/checkpoints/stage1/checkpoint_* 2>/dev/null | head -1)
if [ -z "$S1_CKPT" ]; then
    echo "ERROR: No Stage 1 checkpoint found. Aborting."
    exit 1
fi
echo "[Stage 1] Using checkpoint: $S1_CKPT"

# ── Stage 2 ──────────────────────────────────
echo ""
echo "[Stage 2] Fine-tuning LM with LoRA (baseline, no ROT alignment)..."
echo "Started: $(date)"

export MASTER_PORT=29531
deepspeed --master_port=$MASTER_PORT \
  scripts/train.py \
  --config  configs/stage2_config_qwen3vl_4b.yaml \
  --dataset gsm8kaug \
  --batch_size 16 \
  --num_epochs 2 \
  --lr 2e-5 \
  --deepspeed_config configs/deepspeed_config.json \
  2>&1 | tee output/logs/stage2/train_$(date +%Y%m%d_%H%M%S).log

echo "[Stage 2] Done: $(date)"
echo ""
echo "========================================"
echo "BASELINE PIPELINE COMPLETE: $(date)"
echo "Next: run run_pipeline_optimized.sh with ROTAlignmentLoss"
echo "========================================"
