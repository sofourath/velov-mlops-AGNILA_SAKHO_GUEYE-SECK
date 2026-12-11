from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from velov.api.schemas import PredictionResponse
from velov.features import FEATURES, add_features
from velov.train import METADATA_FILENAME

PAYLOAD = {
    "station_id": 3,
    "timestamp": pd.Timestamp("2026-11-20T10:30:00+01:00"),
    "capacity": 20,
    "bikes_available": 12,
    "temperature": 14.5,
    "is_raining": False,
}


def percentiles(values: list[float]) -> tuple[float, float]:
    return (
        float(np.percentile(values, 50)),
        float(np.percentile(values, 95)),
    )


def run_prediction(model: object, observation: pd.DataFrame) -> tuple[float, float, float, float]:
    started = time.perf_counter()
    frame = pd.DataFrame([observation.iloc[0].to_dict()])
    frame_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    features = add_features(frame)[FEATURES]
    features_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    prediction = float(model.predict(features)[0])
    predict_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    PredictionResponse(
        station_id=int(frame.iloc[0]["station_id"]),
        target_timestamp=frame.iloc[0]["timestamp"] + pd.Timedelta(hours=1),
        predicted_bikes=float(np.clip(prediction, 0, frame.iloc[0]["capacity"])),
        model_version="benchmark",
    )
    response_ms = (time.perf_counter() - started) * 1000
    return frame_ms, features_ms, predict_ms, response_ms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 100, 1000])
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    if args.n < 1 or any(batch < 1 for batch in args.batch):
        parser.error("--n et --batch doivent être positifs")

    metadata = json.loads((args.model_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    expected_sklearn = metadata.get("runtime", {}).get("scikit-learn")
    if expected_sklearn and sklearn.__version__ != expected_sklearn:
        parser.error(
            f"Le modèle a été entraîné avec scikit-learn {expected_sklearn}, "
            f"mais {sklearn.__version__} est installé"
        )
    model = joblib.load(args.model_dir / metadata["artifact"]["file"])
    base = pd.DataFrame([PAYLOAD])

    for _ in range(min(args.n, 50)):
        run_prediction(model, base)

    stage_samples: dict[str, list[float]] = {
        "DataFrame": [],
        "Features": [],
        "model.predict": [],
        "Réponse (clip + schéma)": [],
    }
    for _ in range(args.n):
        timings = run_prediction(model, base)
        for stage, elapsed in zip(stage_samples, timings, strict=True):
            stage_samples[stage].append(elapsed)

    print("| Étape de _predict() | p50 ms | p95 ms |")
    print("|---|---:|---:|")
    total_samples = [sum(samples) for samples in zip(*stage_samples.values(), strict=True)]
    for stage, samples in stage_samples.items():
        p50, p95 = percentiles(samples)
        print(f"| {stage} | {p50:.3f} | {p95:.3f} |")
    p50, p95 = percentiles(total_samples)
    print(f"| **Total instrumenté** | **{p50:.3f}** | **{p95:.3f}** |")

    print("\n| Lignes | model.predict p50 ms / lot | p95 ms / lot | p50 ms / ligne |")
    print("|---:|---:|---:|---:|")
    for batch in args.batch:
        observations = pd.concat([base] * batch, ignore_index=True)
        features = add_features(observations)[FEATURES]
        for _ in range(min(args.n, 50)):
            model.predict(features)
        samples = []
        for _ in range(args.n):
            started = time.perf_counter()
            model.predict(features)
            samples.append((time.perf_counter() - started) * 1000)
        p50, p95 = percentiles(samples)
        print(f"| {batch} | {p50:.3f} | {p95:.3f} | {p50 / batch:.5f} |")


if __name__ == "__main__":
    main()
