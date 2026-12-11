import pandas as pd

from velov import monitor


def test_monitor_alerts_when_model_mae_is_worse_than_persistence(monkeypatch, tmp_path):
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=337, freq="h")
    raw = pd.DataFrame(
        {
            "station_id": [1] * len(timestamps),
            "timestamp": timestamps,
            "capacity": [20] * len(timestamps),
            "bikes_available": [10] * len(timestamps),
            "temperature": [12.0] * len(timestamps),
            "is_raining": [False] * len(timestamps),
        }
    )
    data_path = tmp_path / "history.csv"
    raw.to_csv(data_path, index=False)

    current = pd.DataFrame(
        {
            "source_timestamp": timestamps[-24:],
            "target_timestamp": timestamps[-24:] + pd.Timedelta(hours=1),
            "station_id": [1] * 24,
            "capacity": [20] * 24,
            "bikes_available": [10] * 24,
            "temperature": [12.0] * 24,
            "is_raining": [False] * 24,
            "predicted_bikes": [15.0] * 24,
            "actual_bikes": [10] * 24,
        }
    )
    monkeypatch.setattr(monitor, "_load_current_predictions", lambda *_: current)
    monkeypatch.setattr(
        monitor,
        "create_drift_report",
        lambda *_: {"drifted_columns": 0, "drift_share": 0.0, "drifted_features": []},
    )

    result = monitor.monitor_predictions(
        "postgresql://unused",
        data_path,
        tmp_path / "reports" / "drift.html",
        days=1,
    )

    assert result["mae_model"] == 5.0
    assert result["mae_persistence"] == 0.0
    assert result["alert"] is True
