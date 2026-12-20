from fastapi.testclient import TestClient

from app.main import create_app

GOOD = {
    "amount": 25000,
    "hour": 2,
    "is_new_device": 1,
    "txn_last_hour": 4,
    "distance_from_home_km": 120,
    "merchant_risk": 0.8,
}


def test_health_reports_model_loaded(trained):
    with TestClient(create_app(trained["model_path"])) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_probability(trained):
    with TestClient(create_app(trained["model_path"])) as client:
        r = client.post("/predict", json=GOOD)
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert isinstance(body["is_fraud"], bool)


def test_risky_transaction_scores_higher_than_safe_one(trained):
    safe = {**GOOD, "amount": 200, "hour": 14, "is_new_device": 0,
            "txn_last_hour": 0, "distance_from_home_km": 2, "merchant_risk": 0.05}
    with TestClient(create_app(trained["model_path"])) as client:
        risky_p = client.post("/predict", json=GOOD).json()["fraud_probability"]
        safe_p = client.post("/predict", json=safe).json()["fraud_probability"]
        assert risky_p > safe_p


def test_invalid_input_is_rejected(trained):
    with TestClient(create_app(trained["model_path"])) as client:
        r = client.post("/predict", json={**GOOD, "hour": 99})
        assert r.status_code == 422


def test_predict_without_model_returns_503(tmp_path):
    with TestClient(create_app(str(tmp_path / "missing.joblib"))) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/predict", json=GOOD).status_code == 503
