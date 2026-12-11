from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import mean_absolute_error

from velov.features import FEATURES, TARGET, add_features, make_training_frame


def create_drift_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    report_path: Path,
) -> dict[str, float | int | list[str]]:
    reference = reference_data.copy()
    current = current_data.copy()
    for frame in (reference, current):
        if "station_id" in frame:
            frame["station_id"] = frame["station_id"].astype("category")

    snapshot = Report([DataDriftPreset()]).run(
        reference_data=reference,
        current_data=current,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(report_path))
    metrics = snapshot.dict()["metrics"]
    drift_metric = next(
        metric
        for metric in metrics
        if metric["metric_name"].startswith("DriftedColumnsCount(")
    )
    drift_summary = drift_metric["value"]
    drifted_features = []
    for metric in metrics:
        if not metric["metric_name"].startswith("ValueDrift("):
            continue
        method = str(metric["config"]["method"]).lower()
        threshold = float(metric["config"]["threshold"])
        metric_value = float(metric["value"])
        is_p_value = "p_value" in method or "p-value" in method
        if (is_p_value and metric_value < threshold) or (
            not is_p_value and metric_value > threshold
        ):
            drifted_features.append(metric["config"]["column"])
    return {
        "drifted_columns": int(drift_summary["count"]),
        "drift_share": float(drift_summary["share"]),
        "drifted_features": drifted_features,
    }


def _load_current_predictions(database_url: str, days: int) -> pd.DataFrame:
    import psycopg

    with psycopg.connect(database_url) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT MAX(target_timestamp) FROM predictions")
            latest = cursor.fetchone()[0]
            if latest is None:
                raise ValueError("Aucune prédiction disponible dans PostgreSQL")
            cursor.execute(
                """
                SELECT source_timestamp, target_timestamp, station_id, capacity,
                       bikes_available, temperature, is_raining, predicted_bikes,
                       actual_bikes
                FROM predictions
                WHERE target_timestamp > %s
                  AND target_timestamp <= %s
                ORDER BY target_timestamp, station_id
                """,
                (latest - timedelta(days=days), latest),
            )
            rows = cursor.fetchall()
    columns = [
        "source_timestamp",
        "target_timestamp",
        "station_id",
        "capacity",
        "bikes_available",
        "temperature",
        "is_raining",
        "predicted_bikes",
        "actual_bikes",
    ]
    return pd.DataFrame(rows, columns=columns)


def monitor_predictions(
    database_url: str,
    data_path: Path,
    report_path: Path,
    days: int = 7,
) -> dict[str, object]:
    if days < 1:
        raise ValueError("days doit être supérieur à zéro")

    raw = pd.read_csv(data_path, parse_dates=["timestamp"])
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    frame = make_training_frame(raw)
    history_end = frame["timestamp"].max()
    reference_end = history_end - pd.Timedelta(days=days)
    reference_start = reference_end - pd.Timedelta(days=days)
    reference = frame.loc[
        (frame["timestamp"] > reference_start) & (frame["timestamp"] <= reference_end)
    ].copy()

    current = _load_current_predictions(database_url, days)
    if current.empty or current["actual_bikes"].isna().any():
        raise ValueError("La fenêtre courante ne contient pas de vérité terrain complète")
    expected_rows = days * 24 * raw["station_id"].nunique()
    if len(reference) != expected_rows or len(current) != expected_rows:
        raise ValueError(
            f"Fenêtres incomplètes: référence={len(reference)}, courant={len(current)}, "
            f"attendu={expected_rows}"
        )

    current_raw = current.rename(columns={"source_timestamp": "timestamp"})
    current_features = add_features(current_raw)[FEATURES].copy()
    current_features[TARGET] = current["actual_bikes"].to_numpy()
    reference_features = add_features(reference)[FEATURES].copy()
    reference_features[TARGET] = reference[TARGET].to_numpy()
    drift = create_drift_report(
        reference_features,
        current_features,
        report_path,
    )

    mae_model = float(
        mean_absolute_error(current["actual_bikes"], current["predicted_bikes"])
    )
    mae_persistence = float(
        mean_absolute_error(current["actual_bikes"], current["bikes_available"])
    )
    result: dict[str, object] = {
        "days": days,
        "rows": len(current),
        "reference_start": reference["timestamp"].min().isoformat(),
        "reference_end": reference["timestamp"].max().isoformat(),
        "current_start": current["target_timestamp"].min().isoformat(),
        "current_end": current["target_timestamp"].max().isoformat(),
        "mae_model": mae_model,
        "mae_persistence": mae_persistence,
        "alert": mae_model > mae_persistence,
        **drift,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    (report_path.parent / "monitor-metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Surveille dérive et qualité réelle du modèle.")
    parser.add_argument("--db", default=os.environ.get("DATABASE_URL"))
    parser.add_argument("--data", type=Path, default=Path("data/velov_history.csv"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    if not args.db:
        parser.error("--db ou DATABASE_URL est requis")
    result = monitor_predictions(
        args.db,
        args.data,
        args.out / "drift.html",
        args.days,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["alert"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
