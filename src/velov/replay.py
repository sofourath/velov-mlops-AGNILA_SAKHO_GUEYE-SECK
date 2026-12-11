from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg
from sklearn.metrics import mean_absolute_error

from velov.features import FEATURES, TARGET, make_training_frame
from velov.monitor import create_drift_report
from velov.train import METADATA_FILENAME, MODEL_FILENAME, sha256_of, temporal_split


def persist_replay(
    database_url: str,
    predictions: pd.DataFrame,
    model_version: str,
) -> None:
    create_table = """
        CREATE TABLE IF NOT EXISTS replay_predictions (
            station_id INTEGER NOT NULL,
            target_timestamp TIMESTAMPTZ NOT NULL,
            model_version TEXT NOT NULL,
            predicted_bikes DOUBLE PRECISION NOT NULL,
            persistence_prediction DOUBLE PRECISION NOT NULL,
            actual_bikes INTEGER NOT NULL,
            PRIMARY KEY (station_id, target_timestamp, model_version)
        )
    """
    insert_rows = """
        INSERT INTO replay_predictions (
            station_id, target_timestamp, model_version, predicted_bikes,
            persistence_prediction, actual_bikes
        )
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (station_id, target_timestamp, model_version)
        DO UPDATE SET
            predicted_bikes = EXCLUDED.predicted_bikes,
            persistence_prediction = EXCLUDED.persistence_prediction,
            actual_bikes = EXCLUDED.actual_bikes
    """
    rows = [
        (
            int(row.station_id),
            row.timestamp.to_pydatetime() + pd.Timedelta(hours=1),
            model_version,
            float(row.predicted_bikes),
            float(row.bikes_available),
            int(row[TARGET]),
        )
        for _, row in predictions.iterrows()
    ]
    with psycopg.connect(database_url) as connection:
        with connection.cursor() as cursor:
            cursor.execute(create_table)
            cursor.executemany(insert_rows, rows)


def run_replay(
    data_path: Path,
    model_dir: Path,
    report_dir: Path,
    days: int = 7,
) -> dict[str, object]:
    if days < 1:
        raise ValueError("days doit être supérieur à zéro")

    metadata_path = model_dir / METADATA_FILENAME
    model_path = model_dir / MODEL_FILENAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if sha256_of(model_path) != metadata["artifact"]["sha256"]:
        raise RuntimeError(f"Empreinte invalide pour {model_path}")
    if sha256_of(data_path) != metadata["data_sha256"]:
        raise RuntimeError(f"Les données {data_path} ne correspondent pas au hash du modèle")

    raw = pd.read_csv(data_path, parse_dates=["timestamp"])
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    frame = make_training_frame(raw)
    train_frame, test_frame = temporal_split(frame, int(metadata["metrics"]["test_days"]))
    if days >= int(metadata["metrics"]["test_days"]):
        raise ValueError("La période de rejeu doit être plus courte que le holdout du modèle")

    replay_end = test_frame["timestamp"].max()
    replay_start = replay_end - pd.Timedelta(days=days)
    replay = test_frame.loc[
        (test_frame["timestamp"] > replay_start) & (test_frame["timestamp"] <= replay_end)
    ].copy()
    reference_end = train_frame["timestamp"].max()
    reference_start = reference_end - pd.Timedelta(days=days)
    reference = train_frame.loc[
        (train_frame["timestamp"] > reference_start) & (train_frame["timestamp"] <= reference_end)
    ]
    expected_rows = days * 24 * raw["station_id"].nunique()
    if len(replay) != expected_rows or len(reference) != expected_rows:
        raise ValueError(
            f"Fenêtres incomplètes: rejeu={len(replay)}, référence={len(reference)}, attendu={expected_rows}"
        )

    model = joblib.load(model_path)
    replay["predicted_bikes"] = np.clip(
        model.predict(replay[FEATURES]),
        0,
        replay["capacity"],
    )
    mae_model = float(mean_absolute_error(replay[TARGET], replay["predicted_bikes"]))
    mae_persistence = float(mean_absolute_error(replay[TARGET], replay["bikes_available"]))

    drift_columns = FEATURES + [TARGET]
    drift = create_drift_report(
        reference[drift_columns],
        replay[drift_columns],
        report_dir / "drift-report.html",
    )
    result: dict[str, object] = {
        "source": str(data_path),
        "data_sha256": metadata["data_sha256"],
        "model_version": metadata["model_version"],
        "evaluation": "holdout local TP5, sans données synthétiques",
        "days": days,
        "rows": len(replay),
        "reference_start": reference["timestamp"].min().isoformat(),
        "reference_end": reference["timestamp"].max().isoformat(),
        "replay_start": replay["timestamp"].min().isoformat(),
        "replay_end": replay["timestamp"].max().isoformat(),
        "mae_model": mae_model,
        "mae_persistence": mae_persistence,
        **drift,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "replay-metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    database_url = os.environ["DATABASE_URL"]
    persist_replay(database_url, replay, metadata["model_version"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Rejoue le holdout local du modèle Vélo'v.")
    parser.add_argument("--data", type=Path, default=Path("data/velov_history.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/tp6"))
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    result = run_replay(args.data, args.model_dir, args.report_dir, args.days)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
