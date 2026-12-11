from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import psycopg
from sklearn.metrics import mean_absolute_error

from velov.features import FEATURES, TARGET, add_features, make_training_frame
from velov.monitor import create_drift_report


def _request_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    parsed_url = urlparse(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError("L'URL de l'API doit utiliser HTTP ou HTTPS")
    request = urllib.request.Request(  # noqa: S310 - URL scheme validated above
        url,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"Content-Type": "application/json"} if payload is not None else {},
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - URL restricted to HTTP(S)
        return json.loads(response.read().decode("utf-8"))


def _persist_predictions(database_url: str, predictions: pd.DataFrame) -> None:
    database_url = database_url.replace("postgresql+psycopg://", "postgresql://", 1)
    migrate_table = """
        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS source_timestamp TIMESTAMPTZ;
        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS target_timestamp TIMESTAMPTZ;
        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS actual_bikes INTEGER;
        ALTER TABLE predictions ALTER COLUMN created_at SET DEFAULT now();
        UPDATE predictions
        SET source_timestamp = observed_at,
            target_timestamp = observed_at + INTERVAL '1 hour'
        WHERE source_timestamp IS NULL OR target_timestamp IS NULL;
        DELETE FROM predictions
        WHERE id NOT IN (
            SELECT MIN(id)
            FROM predictions
            GROUP BY station_id, target_timestamp, model_version
        );
        CREATE UNIQUE INDEX IF NOT EXISTS predictions_replay_key
            ON predictions (station_id, target_timestamp, model_version);
    """
    create_table = """
        CREATE TABLE IF NOT EXISTS predictions (
            id BIGSERIAL NOT NULL,
            station_id INTEGER NOT NULL,
            source_timestamp TIMESTAMPTZ NOT NULL,
            observed_at TIMESTAMPTZ NOT NULL,
            target_timestamp TIMESTAMPTZ NOT NULL,
            model_version TEXT NOT NULL,
            predicted_bikes DOUBLE PRECISION NOT NULL,
            actual_bikes INTEGER NOT NULL,
            bikes_available INTEGER NOT NULL,
            capacity INTEGER NOT NULL,
            temperature DOUBLE PRECISION NOT NULL,
            is_raining BOOLEAN NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (station_id, target_timestamp, model_version)
        )
    """
    insert_rows = """
        INSERT INTO predictions (
            station_id, source_timestamp, observed_at, target_timestamp,
            model_version, predicted_bikes, actual_bikes, bikes_available,
            capacity, temperature, is_raining
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (station_id, target_timestamp, model_version)
        DO UPDATE SET
            source_timestamp = EXCLUDED.source_timestamp,
            observed_at = EXCLUDED.observed_at,
            predicted_bikes = EXCLUDED.predicted_bikes,
            actual_bikes = EXCLUDED.actual_bikes,
            bikes_available = EXCLUDED.bikes_available,
            capacity = EXCLUDED.capacity,
            temperature = EXCLUDED.temperature,
            is_raining = EXCLUDED.is_raining
    """
    rows = [
        (
            int(row.station_id),
            row.source_timestamp.to_pydatetime(),
            row.timestamp.to_pydatetime(),
            row.target_timestamp.to_pydatetime(),
            str(row.model_version),
            float(row.predicted_bikes),
            int(row.actual_bikes),
            int(row.bikes_available),
            int(row.capacity),
            float(row.temperature),
            bool(row.is_raining),
        )
        for _, row in predictions.iterrows()
    ]
    with psycopg.connect(database_url) as connection:
        with connection.cursor() as cursor:
            cursor.execute(create_table)
            cursor.execute(migrate_table)
            cursor.executemany(insert_rows, rows)


def run_api_replay(
    data_path: Path,
    report_dir: Path,
    database_url: str,
    api_base_url: str,
    days: int = 7,
    now: datetime | None = None,
) -> dict[str, Any]:
    if days < 1:
        raise ValueError("days doit être supérieur à zéro")

    raw = pd.read_csv(data_path, parse_dates=["timestamp"])
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    frame = make_training_frame(raw)
    history_end = frame["timestamp"].max()
    replay_start = history_end - pd.Timedelta(days=days)
    replay = frame.loc[
        (frame["timestamp"] > replay_start) & (frame["timestamp"] <= history_end)
    ].copy()
    reference_start = replay_start - pd.Timedelta(days=days)
    reference = frame.loc[
        (frame["timestamp"] > reference_start) & (frame["timestamp"] <= replay_start)
    ].copy()
    expected_rows = days * 24 * raw["station_id"].nunique()
    if len(replay) != expected_rows or len(reference) != expected_rows:
        raise ValueError(
            f"Fenêtres incomplètes: rejeu={len(replay)}, référence={len(reference)}, attendu={expected_rows}"
        )

    base_url = api_base_url.rstrip("/")
    _request_json(f"{base_url}/ready")
    model_info = _request_json(f"{base_url}/v1/model")
    model_version = str(model_info["model_version"])
    if not model_info.get("data", {}).get("path"):
        raise ValueError("L'API ne publie pas le chemin de données du modèle")

    current_time = now or datetime.now(UTC)
    if current_time.tzinfo is None or current_time.utcoffset() is None:
        raise ValueError("now doit inclure un fuseau horaire")
    replay_at = current_time.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    shift = replay_at - history_end.to_pydatetime()
    if shift < timedelta(0):
        raise ValueError("La date de replay doit être postérieure à la fenêtre historique")

    predictions: list[dict[str, Any]] = []
    for row in replay.itertuples(index=False):
        source_timestamp = row.timestamp.to_pydatetime()
        observed_at = source_timestamp + shift
        payload = {
            "station_id": int(row.station_id),
            "capacity": int(row.capacity),
            "bikes_available": int(row.bikes_available),
            "temperature": float(row.temperature),
            "is_raining": bool(row.is_raining),
            "timestamp": observed_at.isoformat(),
        }
        response = _request_json(f"{base_url}/v1/predict", payload)
        if str(response["model_version"]) != model_version:
            raise RuntimeError("La version du modèle API a changé pendant le replay")
        target_timestamp = pd.Timestamp(response["target_timestamp"])
        if target_timestamp.tzinfo is None:
            raise ValueError("L'API a renvoyé un target_timestamp sans fuseau")
        predictions.append(
            {
                "station_id": int(row.station_id),
                "source_timestamp": source_timestamp,
                "timestamp": observed_at,
                "target_timestamp": target_timestamp.to_pydatetime(),
                "model_version": model_version,
                "predicted_bikes": float(response["predicted_bikes"]),
                "actual_bikes": int(getattr(row, TARGET)),
                "bikes_available": int(row.bikes_available),
                "capacity": int(row.capacity),
                "temperature": float(row.temperature),
                "is_raining": bool(row.is_raining),
            }
        )
        if len(predictions) % 100 == 0:
            print(f"Prédictions API: {len(predictions)}/{expected_rows}", file=sys.stderr, flush=True)

    prediction_frame = pd.DataFrame(predictions)
    current_for_drift = replay.copy()
    current_for_drift["timestamp"] = current_for_drift["timestamp"] + shift
    reference_features = add_features(reference)[FEATURES].copy()
    reference_features[TARGET] = reference[TARGET].to_numpy()
    current_features = add_features(current_for_drift)[FEATURES].copy()
    current_features[TARGET] = current_for_drift[TARGET].to_numpy()
    drift = create_drift_report(
        reference_features[FEATURES + [TARGET]],
        current_features[FEATURES + [TARGET]],
        report_dir / "drift-report.html",
    )

    result: dict[str, Any] = {
        "source": str(data_path),
        "model_version": model_version,
        "model_data_path": model_info["data"]["path"],
        "evaluation": "historique TP5 rejoué via l'API; données de vérité inchangées",
        "days": days,
        "rows": len(prediction_frame),
        "source_start": replay["timestamp"].min().isoformat(),
        "source_end": replay["timestamp"].max().isoformat(),
        "replay_start": prediction_frame["timestamp"].min().isoformat(),
        "replay_end": prediction_frame["timestamp"].max().isoformat(),
        "mae_model": float(
            mean_absolute_error(prediction_frame["actual_bikes"], prediction_frame["predicted_bikes"])
        ),
        "mae_persistence": float(
            mean_absolute_error(prediction_frame["actual_bikes"], prediction_frame["bikes_available"])
        ),
        **drift,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "replay-metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _persist_predictions(database_url, prediction_frame)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Rejoue une semaine historique via l'API Vélo'v.")
    parser.add_argument("--data", type=Path, default=Path("data/velov_history.csv"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/tp6"))
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL"))
    parser.add_argument("--api-url", default=os.environ.get("API_BASE_URL", "http://api:8000"))
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    if not args.database_url:
        parser.error("--database-url ou DATABASE_URL est requis")
    result = run_api_replay(
        args.data,
        args.report_dir,
        args.database_url,
        args.api_url,
        args.days,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
