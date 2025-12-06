# -----------------------------------------------------
# Base Image: PyTorch + CUDA 12.1 + Python 3.10
# -----------------------------------------------------
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

# -----------------------------------------------------
# System Dependencies
# -----------------------------------------------------
RUN apt-get update && apt-get install -y \
    git \
    curl \
    wget \
    unzip \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------
# Python Dependencies
# -----------------------------------------------------
RUN pip install --upgrade pip

# Base deps
RUN pip install "numpy<2.0" "packaging<25,>=23.0" nvidia-ml-py3

# PyArrow + datasets
RUN pip install --only-binary=:all: pyarrow==16.1.0
RUN pip install datasets "fsspec==2023.9.0"

# Accelerate / HF
RUN pip install accelerate safetensors bitsandbytes

# Transformers + PEFT
RUN pip install "transformers>=4.46.0" "peft>=0.17.0"

# Diffusers (LoRA trainer)
RUN pip install git+https://github.com/huggingface/diffusers.git@v0.31.0

RUN pip install tensorboard

# -----------------------------------------------------
# SageMaker Training ENV Variables
# -----------------------------------------------------
ENV PYTHONUNBUFFERED=1

# Required paths for SageMaker
ENV SM_MODEL_DIR=/opt/ml/model
ENV SM_OUTPUT_DATA_DIR=/opt/ml/output
ENV SM_CHANNEL_TRAIN=/opt/ml/input/data/train
ENV SM_CHANNEL_TEST=/opt/ml/input/data/test
ENV SM_CHANNEL_VAL=/opt/ml/input/data/val

# Working directory
WORKDIR /opt/ml/code

# -----------------------------------------------------
# Copy your training files into the image
# -----------------------------------------------------
COPY train_lora_sdxl.py .
COPY run_training.sh .
RUN chmod +x run_training.sh

# -----------------------------------------------------
# Entry point called by SageMaker
# -----------------------------------------------------
ENTRYPOINT ["bash", "/opt/ml/code/run_training.sh"]