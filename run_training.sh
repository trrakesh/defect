#!/bin/bash
set -e

echo "========================================================="
echo "       🚀 SDXL LoRA Training — SageMaker Container       "
echo "========================================================="

echo "📂 Training data directory:       $SM_CHANNEL_TRAIN"
echo "📦 Model output directory:        $SM_MODEL_DIR"
echo "📝 Training script:               train_lora_sdxl.py"
echo "========================================================="

DATA_DIR="$SM_CHANNEL_TRAIN"
OUTPUT_DIR="$SM_MODEL_DIR"

# =========================================================
# Training Hyperparameters
# =========================================================
BASE_MODEL="stabilityai/stable-diffusion-xl-base-1.0"
RESOLUTION=768
EPOCHS=20
LR=1e-4
BATCH_SIZE=1
GRAD_ACCUM=4
RANK=8

echo "🔧 Using:"
echo "- Base model:   $BASE_MODEL"
echo "- Resolution:   $RESOLUTION"
echo "- Epochs:       $EPOCHS"
echo "- LR:           $LR"
echo "- Batch size:   $BATCH_SIZE"
echo "- Grad accum:   $GRAD_ACCUM"
echo "- Rank:         $RANK"
echo "========================================================="

# =========================================================
# Detect GPU count (for AMP & distributed)
# =========================================================
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "🖥️  Detected GPUs: $GPU_COUNT"

# =========================================================
# Accelerate Config (Auto-generate)
# =========================================================
cat <<EOF > /root/.cache/huggingface/accelerate/default_config.yaml
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
num_processes: $GPU_COUNT
mixed_precision: bf16
use_cpu: false
EOF

echo "🛠️  Generated accelerate config:"
cat /root/.cache/huggingface/accelerate/default_config.yaml
echo "========================================================="


# =========================================================
# Start training
# =========================================================

echo "🚀 Starting SDXL LoRA training with Accelerate..."
accelerate launch --mixed_precision="bf16" \
  /opt/ml/code/train_lora_sdxl.py \
  --pretrained_model_name_or_path=$BASE_MODEL \
  --train_data_dir=$DATA_DIR \
  --caption_column="text" \
  --resolution=$RESOLUTION \
  --train_batch_size=$BATCH_SIZE \
  --gradient_accumulation_steps=$GRAD_ACCUM \
  --learning_rate=$LR \
  --lr_scheduler="cosine" \
  --lr_warmup_steps=100 \
  --num_train_epochs=$EPOCHS \
  --seed=42 \
  --rank=$RANK \
  --use_8bit_adam \
  --checkpointing_steps=100 \
  --validation_prompt="a small metallic mesh fragment among rice crackers" \
  --validation_epochs=10 \
  --report_to="none" \
  --output_dir="$OUTPUT_DIR"

EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "❌ ERROR: Training failed with exit code $EXIT_CODE"
    exit $EXIT_CODE
fi

echo "========================================================="
echo "✅ Training complete — LoRA weights saved to $SM_MODEL_DIR"
echo "========================================================="