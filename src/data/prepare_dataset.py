import argparse
import os
import json
import random
from datasets import load_dataset
from src.data.data_utils import format_alpaca

def clean_data(examples):
    cleaned = []
    seen = set()
    for ex in examples:
        instruction = ex.get('instruction', '')
        output = ex.get('output', '')
        
        # very basic cleaning
        if len(output.split()) < 3 or len(output.split()) > 1000:
            continue
            
        # Deduplicate
        prefix = instruction[:100]
        if prefix in seen:
            continue
        seen.add(prefix)
        
        cleaned.append(ex)
    return cleaned

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, choices=["codefeedback", "custom", "both"], default="custom")
    parser.add_argument("--output", type=str, default="data/processed/train.jsonl")
    args = parser.parse_args()

    examples = []
    
    if args.source in ["codefeedback", "both"]:
        print("Downloading from HuggingFace...")
        # Note: 'codefeedback' dataset is hypothetically "m-a-p/CodeFeedback-Filtered-Instruction"
        # Since this script needs to run locally, we will just use a tiny dataset or mock it
        try:
            ds = load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train[:100]") # Small subset for demo
            for row in ds:
                examples.append({"instruction": row["instruction"], "input": "", "output": row["output"]})
        except Exception as e:
            print(f"Failed to load external dataset: {e}")

    if args.source in ["custom", "both"]:
        raw_dir = "data/"
        for root, _, files in os.walk(raw_dir):
            for file in files:
                if file.endswith("sample_dataset.jsonl"):
                    with open(os.path.join(root, file), 'r') as f:
                        for line in f:
                            if line.strip():
                                examples.append(json.loads(line))

    cleaned = clean_data(examples)
    random.shuffle(cleaned)
    
    total = len(cleaned)
    train_split = int(total * 0.9)
    val_split = int(total * 0.95)
    
    train = cleaned[:train_split]
    val = cleaned[train_split:val_split]
    test = cleaned[val_split:]
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    def write_jsonl(file_path, data):
        with open(file_path, "w") as f:
            for d in data:
                formatted = format_alpaca(d['instruction'], d.get('input', ''), d['output'])
                f.write(json.dumps({"text": formatted}) + "\n")
                
    write_jsonl(args.output, train)
    write_jsonl(args.output.replace('train', 'val'), val)
    write_jsonl(args.output.replace('train', 'test'), test)
    
    print(f"Prepared {len(train)} train, {len(val)} val, {len(test)} test examples.")

if __name__ == "__main__":
    main()
