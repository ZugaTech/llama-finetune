import os
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .pipeline import InferencePipeline

app = FastAPI(title="CodeLlama Fine-Tuned API")

# Load pipeline globally on startup
pipeline = None

class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9

@app.on_event("startup")
def load_startup():
    global pipeline
    base_model = os.getenv("BASE_MODEL", "codellama/CodeLlama-7b-hf")
    adapter = os.getenv("ADAPTER_PATH", None)
    if adapter and not os.path.exists(adapter):
        print(f"Warning: Adapter path {adapter} not found. Running base model only.")
        adapter = None
    
    print("Starting pipeline engine...")
    try:
         # Skip heavy loading during pure test mocking
         if not os.getenv("MOCK_INFERENCE"):
              pipeline = InferencePipeline(base_model, adapter)
    except Exception as e:
         print(f"Failed to load engine on startup: {e}")

@app.post("/generate")
def generate_code(request: GenerateRequest):
    if not pipeline and not os.getenv("MOCK_INFERENCE"):
        raise HTTPException(status_code=503, detail="Model engine not assigned")
        
    if os.getenv("MOCK_INFERENCE"):
        return {"generated_text": "mocked code", "tokens_per_second": 100, "model_name": "mock"}

    text, speed = pipeline.generate(
        request.prompt,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
        top_p=request.top_p
    )
    
    return {
        "generated_text": text,
        "tokens_per_second": round(speed, 2),
        "model_name": pipeline.model.config.name_or_path
    }

@app.get("/health")
def health():
    gpu_mem = 0.0
    if torch.cuda.is_available():
        gpu_mem = torch.cuda.memory_allocated() / (1024**3)
    
    return {
        "status": "ok",
        "model_loaded": pipeline is not None or bool(os.getenv("MOCK_INFERENCE")),
        "gpu_memory_used_gb": round(gpu_mem, 2)
    }

@app.get("/model-info")
def model_info():
    adapter = os.getenv("ADAPTER_PATH", None)
    return {
        "base_model": os.getenv("BASE_MODEL", "codellama/CodeLlama-7b-hf"),
        "adapter_path": adapter,
        "lora_rank": 16 if adapter else "N/A",
        "quantization": "4-bit NF4" if torch.cuda.is_available() else "None"
    }
