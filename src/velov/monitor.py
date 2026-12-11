from __future__ import annotations

from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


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
