import time
import torch
from .model_loader import load_model

class InferencePipeline:
    def __init__(self, base_model="codellama/CodeLlama-7b-hf", adapter=None):
        self.model, self.tokenizer = load_model(base_model, adapter)
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def generate(self, prompt: str, max_new_tokens: int = 128, temperature: float = 0.7, top_p: float = 0.9):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        start = time.time()
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
        latency = time.time() - start
        
        # Decode only the newly generated tokens
        input_len = inputs.input_ids.shape[1]
        new_tokens = outputs[0][input_len:]
        result_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        
        tokens_per_second = len(new_tokens) / latency if latency > 0 else 0
        return result_text, tokens_per_second
