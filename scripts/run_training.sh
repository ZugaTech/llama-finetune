#!/bin/bash
# Launcher script to safely run training with correct environment

CONFIG_FILE=${1:-"configs/small_gpu_config.yaml"}

echo "Starting training with config: $CONFIG_FILE"

export CUDA_VISIBLE_DEVICES=0
# Prevent tokenizers parallelism deadlock
export TOKENIZERS_PARALLELISM=false

python -m src.training.train --config $CONFIG_FILE
