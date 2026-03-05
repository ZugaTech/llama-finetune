def format_alpaca(instruction: str, input_text: str, output: str) -> str:
    """Format prompt using the Alpaca template standard for fine-tuning."""
    if input_text and input_text.strip():
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
    return prompt
