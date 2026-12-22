from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_trang_chu() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "EpiNet" in response.text