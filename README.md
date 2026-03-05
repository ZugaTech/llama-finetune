# CodeLlama Fine-Tuning Pipeline (QLoRA)

A full toolchain to build, train, and host fine-tuned developer coding assistants leveraging HuggingFace PEFT and QLoRA quantization frameworks. Extends CodeLlama base weights seamlessly.

## Hardware Requirements
| Action | GPU | CPU | Memory |
| :--- | :--- | :--- | :--- |
| **Training (QLoRA 4-bit)** | Min 16GB VRAM (T4, RTX 4080) | 4 vCPU | 32 GB |
| **Inference API (4-bit)** | Min 8GB VRAM (RTX 3070) | 2 vCPU | 16 GB |

## Workflow

1. **Install Environment**
   ```bash
   pip install -r requirements-train.txt
   huggingface-cli login
   ```
2. **Download Datasets and Format to JSONL**
   ```bash
   python -m src.data.prepare_dataset --source custom --output data/processed/train.jsonl
   ```
3. **Launch the Quantized Trainer**
   ```bash
   sh scripts/run_training.sh configs/small_gpu_config.yaml
   ```
4. **Evaluate Fidelity vs Base**
   ```bash
   python -m src.evaluation.evaluate
   ```
5. **Serve the FastAPI Host**
   ```bash
   uvicorn src.inference.api:app --host 0.0.0.0 --port 8000
   ```

## Creating Custom Datasets
Insert arbitrary `jsonl` files into `data/raw/*.jsonl`. The build scripts handle Alpaca token formatting identically to huggingface pipelines globally:

```json
{"instruction": "Make a python api", "input": "", "output": "import fastapi\n..."}
```

Check out [`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb) to test the build end-to-end on a free Google Colab session!
