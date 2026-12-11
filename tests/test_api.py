"""Testes de integração dos endpoints REST em FastAPI."""

from fastapi.testclient import TestClient

from src.api.main import app, predictor


def sample_request() -> dict:
    """Retorna um registro válido de exemplo para requisições de inferência."""
    return {
        "age": 42,
        "job": "admin.",
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "aug",
        "day_of_week": "thu",
        "campaign": 1,
        "pdays": 999,
        "previous": 0,
        "poutcome": "nonexistent",
        "emp.var.rate": 1.4,
        "cons.price.idx": 93.444,
        "cons.conf.idx": -36.1,
        "euribor3m": 4.965,
        "nr.employed": 5228.1,
    }


def test_health_and_model_info() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert predictor.is_loaded

        info_resp = client.get("/model/info")
        assert info_resp.status_code == 200
        info = info_resp.json()
        assert "metrics" in info
        assert "best_model" in info


def test_predict_single_valid_and_invalid() -> None:
    with TestClient(app) as client:
        resp = client.post("/predict", json=sample_request())
        assert resp.status_code == 200
        data = resp.json()
        assert data["prediction"] in {"yes", "no"}
        assert 0.0 <= data["probability_yes"] <= 1.0
        assert data["model_name"]

        # O campo extra de vazamento 'duration' deve ser rejeitado
        invalid_extra = sample_request()
        invalid_extra["duration"] = 300
        assert client.post("/predict", json=invalid_extra).status_code == 422

        # Histórico inconsistente deve ser rejeitado
        invalid_history = sample_request()
        invalid_history["previous"] = 2
        invalid_history["poutcome"] = "nonexistent"
        assert client.post("/predict", json=invalid_history).status_code == 422


def test_predict_batch_valid_and_empty() -> None:
    with TestClient(app) as client:
        r1 = sample_request()
        r2 = sample_request()
        r2["previous"] = 1
        r2["pdays"] = 6
        r2["poutcome"] = "success"

        resp = client.post("/predict/batch", json={"records": [r1, r2]})
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 2
        assert len(body["predictions"]) == 2

        empty_resp = client.post("/predict/batch", json={"records": []})
        assert empty_resp.status_code == 422
