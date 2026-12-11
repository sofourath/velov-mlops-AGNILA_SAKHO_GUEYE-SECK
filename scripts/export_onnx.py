from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
from sklearn.metrics import mean_absolute_error

from velov.features import FEATURES, TARGET, make_training_frame
from velov.train import METADATA_FILENAME, MODEL_FILENAME, sha256_of


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def export_and_compare(
    data_path: Path = Path("data/velov_history.csv"),
    model_dir: Path = Path("models"),
    output_dir: Path = Path("benchmarks/tp5-stretch/artifacts"),
) -> dict[str, object]:
    metadata = json.loads((model_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    model_path = model_dir / MODEL_FILENAME
    if sha256_of(model_path) != metadata["artifact"]["sha256"]:
        raise RuntimeError(f"Empreinte invalide pour {model_path}")
    if sha256_of(data_path) != metadata["data_sha256"]:
        raise RuntimeError(f"Les données {data_path} ne correspondent pas au hash du modèle")

    raw = pd.read_csv(data_path, parse_dates=["timestamp"])
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    comparison_frame = make_training_frame(raw)
    sklearn_model = joblib.load(model_path)
    initial_types = [
        ("station_id", StringTensorType([None, 1])),
        *[(feature, FloatTensorType([None, 1])) for feature in FEATURES[1:]],
    ]
    converted = convert_sklearn(
        sklearn_model,
        initial_types=initial_types,
        target_opset=18,
    )
    onnx.checker.check_model(converted)
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "model.onnx"
    onnx_path.write_bytes(converted.SerializeToString())

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_inputs = {item.name for item in session.get_inputs()}
    if onnx_inputs != set(FEATURES):
        raise RuntimeError(f"Entrées ONNX inattendues: {sorted(onnx_inputs)}")
    features = comparison_frame[FEATURES]
    feed = {
        feature: (
            features[[feature]].to_numpy(dtype=object)
            if feature == "station_id"
            else features[[feature]].to_numpy(dtype=np.float32)
        )
        for feature in FEATURES
    }
    expected = sklearn_model.predict(features)
    actual = session.run(None, feed)[0].reshape(-1)
    max_absolute_error = float(np.max(np.abs(expected - actual)))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
    target = comparison_frame[TARGET].to_numpy(dtype=float)

    sklearn_times: list[float] = []
    onnx_times: list[float] = []
    for _ in range(7):
        started = time.perf_counter()
        sklearn_model.predict(features)
        sklearn_times.append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        session.run(None, feed)
        onnx_times.append((time.perf_counter() - started) * 1000)

    artifact_metadata = {
        "model_version": metadata["model_version"],
        "source_model_sha256": metadata["artifact"]["sha256"],
        "features": FEATURES,
        "artifact": {
            "file": "model.onnx",
            "sha256": sha256_bytes(onnx_path.read_bytes()),
        },
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(artifact_metadata, indent=2),
        encoding="utf-8",
    )
    result: dict[str, object] = {
        "model_version": metadata["model_version"],
        "comparison_rows": len(comparison_frame),
        "comparison_scope": "entire supplied history; equivalence check, not independent evaluation",
        "onnx_size_bytes": onnx_path.stat().st_size,
        "sklearn_size_bytes": model_path.stat().st_size,
        "max_absolute_prediction_error": max_absolute_error,
        "mae_sklearn": float(mean_absolute_error(target, expected)),
        "mae_onnx": float(mean_absolute_error(target, actual)),
        "sklearn_predict_batch_ms_median": float(np.median(sklearn_times)),
        "onnx_predict_batch_ms_median": float(np.median(onnx_times)),
        "inputs": sorted(onnx_inputs),
        "backend_default_changed": False,
    }
    (output_dir / "export-report.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return result


def main() -> None:
    print(json.dumps(export_and_compare(), indent=2))


if __name__ == "__main__":
    main()
