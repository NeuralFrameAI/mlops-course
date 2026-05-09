"""Unit tests for FastAPI endpoints."""

from fastapi.testclient import TestClient

import api.app as app_module


client = TestClient(app_module.app)


def test_health_check():
    # Confirm that the API is responsive
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_endpoint(monkeypatch):
    # Ensure predict endpoint returns mocked response
    def fake_predict_batch(payload):
        return {"model_version": "model_test.joblib", "predictions": [1]}

    monkeypatch.setattr(app_module, "predict_batch", fake_predict_batch)

    response = client.post(
        "/predict",
        json={
            "passengers": [
                {
                    "PassengerId": 1,
                    "Pclass": 3,
                    "Name": "Braund, Mr. Owen Harris",
                    "Sex": "male",
                    "Age": 22,
                    "SibSp": 1,
                    "Parch": 0,
                    "Ticket": "A/5 21171",
                    "Fare": 7.25,
                    "Cabin": None,
                    "Embarked": "S",
                }
            ]
        },
    )

    assert response.status_code == 200
    assert response.json()["predictions"] == [1]


def test_train_endpoint(monkeypatch):
    # Ensure train endpoint returns mocked response
    class DummyPath:
        name = "model_test.joblib"

        def __str__(self):
            return "models/model_test.joblib"

    def fake_train_run():
        return DummyPath()

    monkeypatch.setattr(app_module, "train_run", fake_train_run)

    response = client.post("/train")
    assert response.status_code == 200
    assert response.json()["model_version"] == "model_test.joblib"


def test_evaluate_endpoint(monkeypatch):
    # Ensure evaluate endpoint returns mocked response
    def fake_evaluate_latest():
        return {
            "model_version": "model_test.joblib",
            "metrics": {"accuracy": 1.0},
            "metrics_path": "logs/metrics_test.json",
        }

    monkeypatch.setattr(app_module, "evaluate_latest", fake_evaluate_latest)

    response = client.post("/evaluate")
    assert response.status_code == 200
    assert response.json()["metrics"]["accuracy"] == 1.0
