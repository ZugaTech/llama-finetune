import json
from src.evaluation.metrics import exact_match, bleu_score, pass_at_k
from src.evaluation.benchmark_suite import load_benchmarks

def run_evaluation(model_pipeline):
    """Generates predictions for benchmarks and runs metrics."""
    benchmarks = load_benchmarks()
    
    predictions = []
    references = []
    eval_problems = []
    
    for bm in benchmarks:
        prompt = f"### Instruction:\n{bm['instruction']}\n\n### Response:\n"
        output = model_pipeline.generate(prompt, max_new_tokens=128)
        
        predictions.append(output)
        references.append(bm['expected'])
        
        eval_problems.append({
            "code_samples": [output],
            "tests": bm.get('tests', [])
        })

    em = exact_match(predictions, references)
    bleu = bleu_score(predictions, references)
    p_k = pass_at_k(eval_problems, k=1)
    
    report = {
        "exact_match": em,
        "bleu": bleu,
        "pass@1": p_k
    }
    
    print("\n--- Evaluation Report ---")
    for k, v in report.items():
        print(f"{k}: {v:.4f}")
        
    with open("evaluation_report.json", "w") as f:
        json.dump(report, f, indent=4)
