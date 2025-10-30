from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_predict():
    # provide a sample feature dict from iris
    sample = {"sepal_length":5.1, "sepal_width":3.5, "petal_length":1.4, "petal_width":0.2}
    r = client.post("/predict", json={"features": sample})
    assert r.status_code == 200
    body = r.json()
    assert "prediction" in body
