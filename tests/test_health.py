import pytest
from django.test import Client


@pytest.mark.django_db
def test_health_returns_200():
    client = Client()
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["checks"]["database"] == "ok"


@pytest.mark.django_db
def test_health_json_structure():
    client = Client()
    response = client.get("/health")
    data = response.json()
    assert "status" in data
    assert "checks" in data
