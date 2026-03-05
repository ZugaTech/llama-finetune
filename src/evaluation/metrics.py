import sacrebleu
import subprocess
import signal

def exact_match(predictions, references) -> float:
    matches = 0
    for p, r in zip(predictions, references):
        if p.strip() == r.strip():
            matches += 1
    return matches / len(predictions) if predictions else 0.0

def bleu_score(predictions, references) -> float:
    if not predictions:
        return 0.0
    bleu = sacrebleu.corpus_bleu(predictions, [[r] for r in references])
    return bleu.score

def code_execution_sandbox(code: str, test_cases: list, timeout: int = 5) -> dict:
    """Executes code in a subprocess to check for runtime exceptions."""
    full_code = f"{code}\n" + "\n".join(test_cases)
    
    try:
        process = subprocess.Popen(['python', '-c', full_code],
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE,
                                   text=True)
        try:
            stdout, stderr = process.communicate(timeout=timeout)
            return {"exit_code": process.returncode, "stdout": stdout, "stderr": stderr, "timeout": False}
        except subprocess.TimeoutExpired:
            process.kill()
            return {"exit_code": -1, "stdout": "", "stderr": "Timeout", "timeout": True}
    except Exception as e:
        return {"exit_code": -1, "stdout": "", "stderr": str(e), "timeout": False}

def pass_at_k(problems, k=1) -> float:
    """
    Computes pass@k for a list of generated code solutions against test cases.
    problems = [{"code_samples": ["def...", "def..."], "tests": ["assert..."]}]
    """
    passed_count = 0
    for prob in problems:
        passed_any = False
        samples_to_test = prob["code_samples"][:k]
        for code in samples_to_test:
            res = code_execution_sandbox(code, prob.get("tests", []), timeout=5)
            if res["exit_code"] == 0:
                passed_any = True
                break
        if passed_any:
            passed_count += 1
    return passed_count / len(problems) if problems else 0.0
