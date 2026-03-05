import os
import pytest
from src.data.dataset_validator import validate_dataset
from src.data.data_utils import format_alpaca

def test_dataset_validator():
    fixture_path = "tests/fixtures/test_dataset.jsonl"
    report = validate_dataset(fixture_path, max_tokens=100)
    
    assert report.total == 3
    assert report.valid == 3
    assert report.invalid == 0
    assert len(report.warnings) == 0
    # Average length of JSON payload chars / 4
    assert report.avg_length > 0

def test_alpaca_formatting():
    inst = "Add numbers"
    inp = "1, 2"
    out = "3"
    
    fmt = format_alpaca(inst, inp, out)
    assert "### Instruction:\nAdd numbers" in fmt
    assert "### Input:\n1, 2" in fmt
    assert "### Response:\n3" in fmt
