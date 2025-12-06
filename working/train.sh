#!/bin/bash
set -e

############################################
# CLEAN ENVIRONMENT
############################################
echo "🧹 Removing old packages..."
pip uninstall -y torch torchvision torchaudio pynvml captum pyarrow diffusers transformers peft datasets xformers || true

rm -rf /home/ec2-user/anaconda3/envs/pytorch_p310/lib/python3.10/site-packages/transformers*

############################################
# INSTALL CORE DEPENDENCIES
############################################
echo "📦 Installing core Python libs..."

pip install "numpy<2.0" "packaging<25,>=23.0" nvidia-ml-py

echo "🔥 Installing PyTorch 2.5.1 (CUDA 12.1)..."
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121

echo "📦 Installing PyArrow..."
pip install --only-binary=:all: pyarrow==16.1.0

echo "📦 Installing transformers + peft..."
pip install "transformers>=4.46.0" "peft>=0.17.0"

echo "📦 Installing diffusers v0.31.0 (from GitHub)..."
pip install git+https://github.com/huggingface/diffusers.git

echo "📦 Installing datasets + fsspec..."
pip install --only-binary=pyarrow datasets "fsspec==2023.9.0"

echo "📦 Installing accelerate, safetensors, bitsandbytes..."
pip install accelerate safetensors bitsandbytes

# Clean transformer duplicates again
rm -rf /home/ec2-user/anaconda3/envs/pytorch_p310/lib/python3.10/site-packages/transformers*

pip install "transformers>=4.46.0" "peft>=0.17.0"


############################################
# TRAINING CONFIGURATION
############################################
DATA_DIR="training_data"
METADATA_FILE="training_data/metadata.jsonl"
OUTPUT_DIR="lora_weights"
LOG_DIR="${OUTPUT_DIR}/logs"

BASE_MODEL="stabilityai/stable-diffusion-xl-base-1.0"
RESOLUTION=768
EPOCHS=100
LEARNING_RATE=1e-4
LORA_RANK=8
BATCH_SIZE=1
GRADIENT_ACCUM=4


############################################
# DOWNLOAD TRAINING SCRIPT
############################################
echo "⬇️ Downloading SDXL LoRA training script..."
mkdir -p scripts

curl -L -o scripts/train_lora_sdxl.py \
  https://raw.githubusercontent.com/huggingface/diffusers/main/examples/text_to_image/train_text_to_image_lora_sdxl.py


############################################
# PREPARE OUTPUT DIRECTORY
############################################
mkdir -p "$OUTPUT_DIR"


############################################
# LAUNCH TRAINING WITH ACCELERATE
############################################
echo "🚀 Starting LoRA Training..."

accelerate launch \
  --mixed_precision="bf16" \
  scripts/train_lora_sdxl.py \
  --pretrained_model_name_or_path="$BASE_MODEL" \
  --train_data_dir="$DATA_DIR" \
  --caption_column="text" \
  --resolution=$RESOLUTION \
  --train_batch_size=$BATCH_SIZE \
  --gradient_accumulation_steps=$GRADIENT_ACCUM \
  --learning_rate=$LEARNING_RATE \
  --lr_scheduler="cosine" \
  --lr_warmup_steps=100 \
  --num_train_epochs=$EPOCHS \
  --seed=42 \
  --output_dir="$OUTPUT_DIR" \
  --validation_prompt="a small metallic mesh fragment among rice crackers" \
  --validation_epochs=10 \
  --rank=$LORA_RANK \
  --use_8bit_adam \
  --checkpointing_steps=100 \
  --logging_dir="$LOG_DIR" \
  --report_to="tensorboard" \
  2>&1 | tee "${OUTPUT_DIR}/training_log.txt"

tar -czvf model-weights.tar.gz lora_weights

echo "✅ Training Completed! Logs are saved to ${OUTPUT_DIR}/training_log.txt"