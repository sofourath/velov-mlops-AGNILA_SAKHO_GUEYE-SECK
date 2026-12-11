"""Tests de l'API. Les fixtures (client, valid_payload, model_dir) sont dans conftest.py.

TODO 8 [Must] : faire passer les deux tests ci-dessous (une prédiction valide, une entrée invalide).
TODO 9 [Should] : en ajouter d'autres, par exemple :
  - /health renvoie 200 et /ready 503 quand MODEL_DIR pointe vers un dossier vide
  - un champ inconnu renvoie 422
  - un timestamp sans fuseau ("2026-10-06T08:00:00") renvoie 422
  - la prédiction est comprise entre 0 et capacity
  - (Stretch) une station jamais vue à l'entraînement ne fait pas planter l'API
"""

import json
from datetime import UTC, datetime

import pytest


def test_predict_valid(client, valid_payload):
    r = client.post("/v1/predict", json=valid_payload)
    assert r.status_code == 200
    assert float(r.headers["x-process-time-ms"]) >= 0
    # 8 h à Lyon (+02:00) + 1 h = 7 h UTC, quel que soit le fuseau dans lequel l'API répond
    target = datetime.fromisoformat(r.json()["target_timestamp"])
    assert target == datetime(2026, 10, 6, 7, tzinfo=UTC)


def test_predict_rejects_bikes_above_capacity(client, valid_payload):
    r = client.post("/v1/predict", json={**valid_payload, "bikes_available": 25})
    assert r.status_code == 422


def test_metrics_expose_loaded_model_version(client):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert 'velov_model_info{model_version="0.0.0-test"} 1.0' in response.text
    assert "http_requests_total" in response.text


def test_ready_reports_the_active_backend(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["backend"] == "sklearn"


def test_model_reports_training_data_and_version(client):
    response = client.get("/v1/model")

    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "0.0.0-test"
    assert body["data"]["path"].endswith("history.csv")


def test_model_uri_loads_versioned_s3_metadata(monkeypatch, tmp_path):
    from velov.api.main import load_model
    from velov.features import FEATURES

    metadata = {
        "model_version": "7",
        "data_path": "s3://velov-data/training/history.csv",
        "features": FEATURES,
    }
    requested_objects = []

    class Body:
        def read(self):
            return json.dumps(metadata).encode("utf-8")

    class S3Client:
        def get_object(self, *, Bucket, Key):
            requested_objects.append((Bucket, Key))
            return {"Body": Body()}

    model = object()
    monkeypatch.setenv("MODEL_URI", "s3://velov-models/models/v7")
    monkeypatch.setenv("MODEL_BACKEND", "sklearn")
    monkeypatch.setattr("boto3.client", lambda service: S3Client())
    monkeypatch.setattr("velov.api.main._load_sklearn_model", lambda uri: model)

    loaded_model, loaded_metadata = load_model(tmp_path)

    assert loaded_model is model
    assert loaded_metadata["model_version"] == "7"
    assert requested_objects == [("velov-models", "models/v7/metadata.json")]


def test_model_uri_rejects_metadata_from_another_version(monkeypatch, tmp_path):
    from velov.api.main import load_model
    from velov.features import FEATURES

    class Body:
        def read(self):
            return json.dumps(
                {"model_version": "8", "data_path": "data.csv", "features": FEATURES}
            ).encode("utf-8")

    class S3Client:
        def get_object(self, **_):
            return {"Body": Body()}

    monkeypatch.setenv("MODEL_URI", "s3://velov-models/models/v7")
    monkeypatch.setattr("boto3.client", lambda service: S3Client())

    with pytest.raises(RuntimeError, match="version des métadonnées"):
        load_model(tmp_path)
