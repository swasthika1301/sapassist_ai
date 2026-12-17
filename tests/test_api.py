from fastapi.testclient import TestClient

from app.main import app
from app.services.model_service import model_service


VALID = {
    "sap_module": "SAP MM",
    "issue_category": "Purchase Order Processing",
    "priority": "High",
    "issue_summary": "Purchase order creation failure",
    "troubleshooting_steps": ["Inspect the error"],
    "recommended_next_action": "Investigate document",
}


def test_health(monkeypatch):
    monkeypatch.setattr(model_service, "startup", lambda: None)
    monkeypatch.setattr(model_service, "available", True)
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["model_available"] is True


def test_api_input_validation(monkeypatch):
    monkeypatch.setattr(model_service, "startup", lambda: None)
    monkeypatch.setattr(model_service, "available", True)
    with TestClient(app) as client:
        response = client.post("/predict", json={"ticket_description": ""})
        assert response.status_code == 422


def test_api_mocked_prediction(monkeypatch):
    monkeypatch.setattr(model_service, "startup", lambda: None)
    monkeypatch.setattr(model_service, "available", True)
    monkeypatch.setattr(model_service, "predict", lambda ticket: VALID)
    with TestClient(app) as client:
        response = client.post("/predict", json={"ticket_description": "Cannot create purchase order"})
        assert response.status_code == 200
        assert response.json()["sap_module"] == "SAP MM"
