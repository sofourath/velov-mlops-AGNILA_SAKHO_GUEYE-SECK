from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerBase

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"
MODEL_WEIGHTS_SHA256 = "7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa"
DATASET_ID = "nyu-mll/glue"
DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
DATASET_SHA256 = "a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, destination: Path, expected_sha256: str) -> None:
    if not url.startswith("https://huggingface.co/"):
        raise ValueError("Les fichiers de benchmark doivent venir de huggingface.co en HTTPS")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_name(destination.name + ".download")
        try:
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as output:  # noqa: S310
                while chunk := response.read(1 << 20):
                    output.write(chunk)
            temporary.replace(destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    if sha256_of(destination) != expected_sha256:
        raise ValueError(f"SHA-256 invalide pour {destination}")


def load_assets(artifacts_dir: Path) -> tuple[Path, Path]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path.home() / ".cache" / "huggingface"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            cache_dir=str(cache_dir),
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "special_tokens_map.json",
                "tokenizer_config.json",
                "vocab.txt",
            ],
        )
    )
    weights_path = model_dir / "model.safetensors"
    if sha256_of(weights_path) != MODEL_WEIGHTS_SHA256:
        raise ValueError(f"SHA-256 invalide pour {weights_path}")

    dataset_path = artifacts_dir / "sst2-validation.parquet"
    dataset_url = (
        f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}"
        "/sst2/validation-00000-of-00001.parquet"
    )
    fetch(dataset_url, dataset_path, DATASET_SHA256)
    return model_dir, dataset_path


def state_dict_size(model: torch.nn.Module) -> int:
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    return stream.tell()


def evaluate(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    sentences: list[str],
    labels: np.ndarray,
    variant: str,
    batch_size: int = 16,
    latency_repeats: int = 30,
) -> tuple[dict[str, float | int], np.ndarray]:
    model.eval()
    print(f"Évaluation de l'exactitude ({variant})...", file=sys.stderr, flush=True)
    predictions: list[int] = []
    with torch.inference_mode():
        for start in range(0, len(sentences), batch_size):
            batch = tokenizer(
                sentences[start : start + batch_size],
                return_tensors="pt",
                truncation=True,
                max_length=128,
                padding=True,
            )
            logits = model(**batch).logits
            predictions.extend(torch.argmax(logits, dim=1).tolist())

    sample = "A great movie " * 80
    inputs = tokenizer(
        sample,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding="max_length",
    )
    if inputs["input_ids"].shape[1] != 128:
        raise RuntimeError("Le test de latence doit utiliser exactement 128 tokens")
    with torch.inference_mode():
        for _ in range(5):
            model(**inputs)
    latencies_ms: list[float] = []
    print(f"Mesure de latence 128 tokens ({variant})...", file=sys.stderr, flush=True)
    for _ in range(latency_repeats):
        started = time.perf_counter()
        tokenizer(
            sample,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding="max_length",
        )
        with torch.inference_mode():
            model(**inputs)
        latencies_ms.append((time.perf_counter() - started) * 1000)
    predicted = np.asarray(predictions)
    metrics: dict[str, float | int] = {
        "accuracy": float(np.mean(predicted == labels)),
        "accuracy_batch_size": batch_size,
        "latency_input_tokens": 128,
        "latency_repeats": latency_repeats,
        "p50_ms_tokenize_and_infer": float(np.percentile(latencies_ms, 50)),
        "p95_ms_tokenize_and_infer": float(np.percentile(latencies_ms, 95)),
        "mean_ms_tokenize_and_infer": float(np.mean(latencies_ms)),
        "examples_per_second": 1000 / float(np.mean(latencies_ms)),
        "state_dict_size_bytes": state_dict_size(model),
    }
    return metrics, predicted


def run_benchmark(artifacts_dir: Path, output_path: Path, threads: int) -> dict[str, object]:
    model_dir, dataset_path = load_assets(artifacts_dir)
    dataset = pd.read_parquet(dataset_path)
    sentences = dataset["sentence"].astype(str).tolist()
    labels = dataset["label"].to_numpy(dtype=np.int64)
    if not sentences or np.any(labels < 0):
        raise ValueError("Le jeu de validation SST-2 doit contenir des exemples étiquetés")

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    baseline = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        local_files_only=True,
        use_safetensors=True,
    ).cpu().eval()
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True,
        use_fast=True,
    )

    torch_ao_model = torch.ao.quantization.quantize_dynamic(
        baseline,
        {torch.nn.Linear},
        dtype=torch.qint8,
    )

    fp32_metrics, fp32_predictions = evaluate(baseline, tokenizer, sentences, labels, "FP32")
    torch_ao_metrics, torch_ao_predictions = evaluate(
        torch_ao_model,
        tokenizer,
        sentences,
        labels,
        "torch.ao INT8",
    )
    result: dict[str, object] = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_weights_sha256": MODEL_WEIGHTS_SHA256,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "dataset_split": "sst2 validation",
        "examples": len(sentences),
        "accuracy_batch_size": 16,
        "latency_batch_size": 1,
        "max_tokens": 128,
        "threads": threads,
        "runtime": {
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "fp32": fp32_metrics,
        "torch_ao_int8": torch_ao_metrics,
        "fp32_torch_ao_agreement": float(np.mean(fp32_predictions == torch_ao_predictions)),
        "quality_delta_torch_ao_minus_fp32": float(
            torch_ao_metrics["accuracy"] - fp32_metrics["accuracy"]
        ),
        "measured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare DistilBERT FP32 et torch.ao INT8.")
    parser.add_argument("--artifacts", type=Path, default=Path("benchmarks/tp5a/artifacts"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/tp5a/results-pytorch.json"))
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads doit être supérieur à zéro")
    print(json.dumps(run_benchmark(args.artifacts, args.output, args.threads), indent=2))


if __name__ == "__main__":
    main()
