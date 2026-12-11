from datetime import UTC, datetime, timedelta

import pandas as pd

from velov import replay_api


def test_api_replay_shifts_observations_and_persists_api_predictions(monkeypatch, tmp_path):
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=49, freq="h")
    data = pd.DataFrame(
        {
            "station_id": [1] * len(timestamps),
            "timestamp": timestamps,
            "capacity": [20] * len(timestamps),
            "bikes_available": [index % 20 for index in range(len(timestamps))],
            "temperature": [12.0] * len(timestamps),
            "is_raining": [False] * len(timestamps),
        }
    )
    data_path = tmp_path / "history.csv"
    data.to_csv(data_path, index=False)
    requests = []
    persisted = []

    def fake_request(url, payload=None):
        if url.endswith("/ready"):
            return {"status": "ready"}
        if url.endswith("/v1/model"):
            return {"model_version": "3", "data": {"path": "data/history.csv"}}
        requests.append(payload)
        timestamp = datetime.fromisoformat(payload["timestamp"])
        return {
            "model_version": "3",
            "predicted_bikes": float(payload["bikes_available"]),
            "target_timestamp": (timestamp + timedelta(hours=1)).isoformat(),
        }

    monkeypatch.setattr(replay_api, "_request_json", fake_request)
    monkeypatch.setattr(replay_api, "_persist_predictions", lambda _, frame: persisted.append(frame.copy()))
    monkeypatch.setattr(
        replay_api,
        "create_drift_report",
        lambda *_: {"drifted_columns": 0, "drift_share": 0.0, "drifted_features": []},
    )

    result = replay_api.run_api_replay(
        data_path,
        tmp_path / "reports",
        "postgresql://unused",
        "http://api:8000",
        days=1,
        now=datetime(2026, 1, 10, 12, tzinfo=UTC),
    )

    assert result["rows"] == 24
    assert result["model_version"] == "3"
    assert result["model_data_path"] == "data/history.csv"
    assert len(requests) == 24
    assert len(persisted) == 1
    assert persisted[0]["timestamp"].max() == pd.Timestamp("2026-01-10T12:00:00Z")
    assert (
        persisted[0]["predicted_bikes"].to_numpy()
        == persisted[0]["bikes_available"].to_numpy()
    ).all()
