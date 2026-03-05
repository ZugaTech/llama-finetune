import pytest
import os
from fastapi.testclient import TestClient

# Must mock environment before importing app
os.environ["MOCK_INFERENCE"] = "1"
from src.inference.api import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True

def test_generate_mocked():
    response = client.post("/generate", json={
        "prompt": "def multiply(a, b):",
        "max_new_tokens": 10
    })
    
    assert response.status_code == 200
    data = response.json()
    assert data["generated_text"] == "mocked code"
    assert "tokens_per_second" in data

def test_model_info():
    os.environ["ADAPTER_PATH"] = "./mock_adapter"
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["adapter_path"] == "./mock_adapter"
