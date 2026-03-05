#!/bin/bash
# Download a HuggingFace model via CLI
# Requires huggingface-cli installed and logged in

MODEL_ID=${1:-"codellama/CodeLlama-7b-hf"}
DEST_DIR=${2:-"./models/CodeLlama-7b-hf"}

echo "Downloading $MODEL_ID to $DEST_DIR..."
# This requires HF_TOKEN environment variable or `huggingface-cli login`
huggingface-cli download $MODEL_ID --local-dir $DEST_DIR --local-dir-use-symlinks False
echo "Download complete."
