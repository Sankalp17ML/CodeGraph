"""Health check tests."""
from fastapi.testclient import TestClient

from app.main import app


def test_health() -> None:
    """Test health endpoint."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "codegraph-backend"}
