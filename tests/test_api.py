from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health():
    # startup event runs on first request in TestClient
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "warm" in data


def test_sensors_endpoint():
    resp = client.get("/sensors")
    assert resp.status_code == 200
    data = resp.json()
    assert "sensors" in data
    assert isinstance(data["sensors"], list)
