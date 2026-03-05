import json

class ValidationReport:
    def __init__(self, total, valid, invalid, warnings, avg_length, max_length):
        self.total = total
        self.valid = valid
        self.invalid = invalid
        self.warnings = warnings
        self.avg_length = avg_length
        self.max_length = max_length

def validate_dataset(filepath: str, max_tokens: int = 4096) -> ValidationReport:
    total = 0
    valid = 0
    invalid = 0
    warnings = []
    lengths = []
    
    with open(filepath, 'r') as f:
        for i, line in enumerate(f):
            total += 1
            try:
                data = json.loads(line)
                if 'text' not in data:
                    invalid += 1
                    warnings.append(f"Line {i}: Missing 'text' key")
                    continue
                
                text = data['text']
                # Rough token estimation: 1 token ~= 4 chars
                est_tokens = len(text) // 4
                lengths.append(est_tokens)
                
                if est_tokens > max_tokens:
                    warnings.append(f"Line {i}: Exceeds max length ({est_tokens} tokens)")
                
                if text.isupper():
                    warnings.append(f"Line {i}: Text is all uppercase")
                    
                valid += 1
            except json.JSONDecodeError:
                invalid += 1
                warnings.append(f"Line {i}: Invalid JSON")

    avg_len = sum(lengths) / len(lengths) if lengths else 0
    max_len = max(lengths) if lengths else 0
    
    return ValidationReport(total, valid, invalid, warnings, avg_len, max_len)
