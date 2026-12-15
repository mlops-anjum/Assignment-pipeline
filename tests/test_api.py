from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json().get("status") == "ok"


def test_predict_empty_features_returns_400():
    response = client.post("/predict", json={"features": []})
    assert response.status_code == 400
