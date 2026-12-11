import json
import math
import os
from pathlib import Path

from locust import HttpUser, constant, events, task
from urllib3 import disable_warnings
from urllib3.exceptions import InsecureRequestWarning

_server_times_ms: list[float] = []
CAPACITY = 20


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


@events.quitting.add_listener
def report_server_timing(environment) -> None:
    if _server_times_ms:
        print(
            "Server processing time "
            f"(n={len(_server_times_ms)}): "
            f"p50={_percentile(_server_times_ms, 0.50):.2f} ms, "
            f"p95={_percentile(_server_times_ms, 0.95):.2f} ms"
        )
    summary_path = os.environ.get("VELOV_SUMMARY_PATH")
    runner = environment.runner
    if not summary_path or runner is None:
        return
    stats = runner.stats.get("/v1/predict", "POST")
    requests = stats.num_requests
    failures = stats.num_failures
    server_times = {
        "p50": _percentile(_server_times_ms, 0.50),
        "p95": _percentile(_server_times_ms, 0.95),
    } if _server_times_ms else {}
    summary = {
        "requests": requests,
        "failures": failures,
        "requests_per_second": stats.total_rps,
        "p50_ms": stats.get_response_time_percentile(0.50),
        "p95_ms": stats.get_response_time_percentile(0.95),
        "p99_ms": stats.get_response_time_percentile(0.99),
        "server_processing_ms": server_times,
    }
    output = Path(summary_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


class PredictionUser(HttpUser):
    wait_time = constant(0)
    model_version: str | None = None

    def on_start(self) -> None:
        if os.getenv("VELOV_INSECURE_TLS") == "1":
            self.client.verify = False
            disable_warnings(InsecureRequestWarning)

    @task
    def predict(self) -> None:
        with self.client.post(
            "/v1/predict",
            json={
                "station_id": 3,
                "timestamp": "2026-11-20T10:30:00+01:00",
                "capacity": CAPACITY,
                "bikes_available": 12,
                "temperature": 14.5,
                "is_raining": False,
            },
            name="/v1/predict",
            timeout=30,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.error or 'erreur HTTP'}")
                return
            server_time = response.headers.get("X-Process-Time-Ms")
            try:
                server_time_ms = float(server_time)
                if not math.isfinite(server_time_ms) or server_time_ms < 0:
                    raise ValueError("X-Process-Time-Ms doit être fini et positif")
                _server_times_ms.append(server_time_ms)
            except (TypeError, ValueError):
                response.failure("X-Process-Time-Ms absent ou invalide")
                return
            try:
                body = response.json()
                if not isinstance(body, dict):
                    raise ValueError("la réponse JSON n'est pas un objet")
                prediction = body.get("predicted_bikes")
                if (
                    isinstance(prediction, bool)
                    or not isinstance(prediction, (int, float))
                    or not math.isfinite(prediction)
                    or not 0 <= prediction <= CAPACITY
                ):
                    raise ValueError("predicted_bikes absent ou invalide")
                version = body.get("model_version")
                if not isinstance(version, str) or not version:
                    raise ValueError("model_version absent")
                if self.model_version is not None and version != self.model_version:
                    raise ValueError("model_version modifiée pendant le test")
                self.model_version = version
            except (ValueError, TypeError) as exc:
                response.failure(f"Réponse invalide: {exc}")

