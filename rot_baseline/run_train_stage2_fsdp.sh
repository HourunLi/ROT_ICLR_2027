#!/bin/bash
#
# FSDP2 variant of run_train_stage2.sh -- additive, does not touch the
# DeepSpeed path. Launches via `torchrun` instead of the `deepspeed` CLI and
# passes `--strategy fsdp` to scripts/train.py.
#
# Needs torch>=2.4 (torch.distributed.fsdp.fully_shard / FSDP2). See
# scripts/fsdp_utils.py's module docstring for what has and has not been
# validated -- this has only been logic-tested on a single CPU process
# (tests/test_fsdp_utils.py in the parent repo), never on real multi-GPU
# hardware. In particular, `full_finetuning: true` checkpoints are saved as a
# sharded DCP checkpoint directory (fsdp_sharded/), NOT the HF-format single
# file scripts/evaluate.py expects -- see HANDOFF.md.

echo "=========================================="
echo "Stage 2 Training with FSDP2"
echo "=========================================="

cd "$(dirname "$0")"

mkdir -p outputs/checkpoints/stage2
mkdir -p outputs/logs/stage2

NUM_GPUS=${NUM_GPUS:-2}
CONFIG=${CONFIG:-configs/stage2_config_qwen3vl_4b.yaml}
DATASET=${DATASET:-gsm8kaug}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_EPOCHS=${NUM_EPOCHS:-2}
LR=${LR:-2e-5}
SAVE_INTERVAL=${SAVE_INTERVAL:-200}
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}
MASTER_PORT=${MASTER_PORT:-29511}

while [[ $# -gt 0 ]]; do
    case $1 in
        --num_gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --num_epochs)
            NUM_EPOCHS="$2"
            shift 2
            ;;
        --lr)
            LR="$2"
            shift 2
            ;;
        --save_interval)
            SAVE_INTERVAL="$2"
            shift 2
            ;;
        --stage1_checkpoint)
            STAGE1_CHECKPOINT="$2"
            shift 2
            ;;
        --resume_from_checkpoint)
            RESUME_FROM_CHECKPOINT="$2"
            shift 2
            ;;
        --master_port)
            MASTER_PORT="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--num_gpus N] [--config PATH] [--dataset NAME] [--batch_size N] [--num_epochs N] [--lr LR] [--save_interval N] [--stage1_checkpoint PATH] [--resume_from_checkpoint PATH] [--master_port PORT]"
            exit 1
            ;;
    esac
done

if [ ! -f "$CONFIG" ]; then
    echo "Error: Config file not found: $CONFIG"
    exit 1
fi

echo ""
echo "Configuration:"
echo "  Strategy: fsdp (FSDP2, torch.distributed.fsdp.fully_shard)"
echo "  Number of GPUs: $NUM_GPUS"
echo "  Training config: $CONFIG"
echo "  Dataset: $DATASET"
echo "  Batch size: $BATCH_SIZE"
echo "  Number of epochs: $NUM_EPOCHS"
echo "  Learning rate: $LR"
echo "  Save interval: $SAVE_INTERVAL steps"
echo "  Master port: $MASTER_PORT"
if [ -n "$STAGE1_CHECKPOINT" ]; then
    echo "  Stage 1 checkpoint: $STAGE1_CHECKPOINT (NOTE: set 'logging.stage1_checkpoint' in"
    echo "    $CONFIG instead -- train.py reads it from the config file, not this flag;"
    echo "    this matches the existing run_train_stage2.sh behavior)"
fi
if [ -n "$RESUME_FROM_CHECKPOINT" ]; then
    echo "  🔄 Resume from checkpoint: $RESUME_FROM_CHECKPOINT"
fi
echo ""
echo "  NOTE: requires torch>=2.4. If 'torchrun' or this environment's torch"
echo "  predates that, use run_train_stage2.sh (DeepSpeed) instead."
echo ""

export MASTER_PORT=$MASTER_PORT
export MASTER_ADDR=${MASTER_ADDR:-localhost}

echo "Starting Stage 2 FSDP2 training..."
echo "  MASTER_PORT=$MASTER_PORT"
echo "  MASTER_ADDR=$MASTER_ADDR"
TORCHRUN_ARGS=(
    --nproc_per_node=$NUM_GPUS
    --master_port=$MASTER_PORT
    scripts/train.py
    --config "$CONFIG"
    --dataset "$DATASET"
    --batch_size "$BATCH_SIZE"
    --num_epochs "$NUM_EPOCHS"
    --lr "$LR"
    --save_interval "$SAVE_INTERVAL"
    --strategy fsdp
)

if [ -n "$RESUME_FROM_CHECKPOINT" ]; then
    TORCHRUN_ARGS+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi

conda activate deepseek_3.10
torchrun "${TORCHRUN_ARGS[@]}"
