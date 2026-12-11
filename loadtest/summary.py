from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def percentile(values: list[float], percentile_value: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * percentile_value
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def users_from_path(path: Path) -> int:
    match = re.search(r"(?:^|[\\/])(?:u|w)(\d+)(?:[-_.]|$)", str(path))
    if match is None:
        raise ValueError(f"Impossible d'identifier le palier dans {path}")
    return int(match.group(1))


def jsonl_result(path: Path) -> tuple[int, float, list[float], float]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    latencies = [float(row["latency_ms"]) for row in rows]
    errors = sum(row["status"] != 200 for row in rows)
    metadata_path = path.with_suffix(path.suffix + ".meta.json")
    duration = (
        float(json.loads(metadata_path.read_text(encoding="utf-8"))["elapsed_seconds"])
        if metadata_path.exists()
        else 0
    )
    throughput = len(rows) / duration if duration > 0 else 0.0
    error_percent = 100 * errors / len(rows) if rows else 100.0
    return len(rows), throughput, latencies, error_percent


def locust_result(path: Path) -> tuple[int, float, list[float], float]:
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file)
        row = next((item for item in rows if item.get("Name") == "/v1/predict"), None)
    if row is None:
        raise ValueError(f"Aucune ligne /v1/predict dans {path}")
    requests = int(row["Request Count"])
    errors = int(row["Failure Count"])
    latencies = [float(row[column]) for column in ("50%", "95%", "99%")]
    throughput = float(row["Requests/s"])
    error_percent = 100 * errors / requests if requests else 100.0
    return requests, throughput, latencies, error_percent


def locust_json_result(path: Path) -> tuple[int, float, list[float], float]:
    result = json.loads(path.read_text(encoding="utf-8"))
    requests = int(result["requests"])
    failures = int(result["failures"])
    latencies = [float(result[key]) for key in ("p50_ms", "p95_ms", "p99_ms")]
    throughput = float(result["requests_per_second"])
    error_percent = 100 * failures / requests if requests else 100.0
    return requests, throughput, latencies, error_percent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+")
    parser.add_argument("--markdown", action="store_true", help="format the summary as a Markdown table")
    parser.add_argument("--p95-slo-ms", type=float, default=200.0)
    parser.add_argument("--error-slo-percent", type=float, default=1.0)
    args = parser.parse_args()

    print("| Users | Requests | Req/s | p50 ms | p95 ms | p99 ms | Errors % | SLO |")
    print("|---:|---:|---:|---:|---:|---:|---:|:---:|")
    inputs = []
    for result in args.results:
        path = Path(result)
        if path.is_dir():
            inputs.extend(file for file in path.glob("w*.jsonl") if re.fullmatch(r"w\d+\.jsonl", file.name))
            inputs.extend(file for file in path.glob("u*_stats.csv") if re.fullmatch(r"u\d+_stats\.csv", file.name))
            inputs.extend(
                file
                for file in path.glob("u*_summary.json")
                if re.fullmatch(r"u\d+_summary\.json", file.name)
            )
        else:
            inputs.append(path)
    sorted_results = sorted(inputs, key=users_from_path)
    for path in sorted_results:
        if path.suffix.lower() == ".csv":
            requests, throughput, values, error_percent = locust_result(path)
            p50, p95, p99 = values
        elif path.name.endswith("_summary.json"):
            requests, throughput, values, error_percent = locust_json_result(path)
            p50, p95, p99 = values
        else:
            requests, throughput, latencies, error_percent = jsonl_result(path)
            p50 = percentile(latencies, 0.50)
            p95 = percentile(latencies, 0.95)
            p99 = percentile(latencies, 0.99)
        ok = p95 < args.p95_slo_ms and error_percent < args.error_slo_percent
        print(
            f"| {users_from_path(path)} | {requests} | {throughput:.2f} | "
            f"{p50:.1f} | {p95:.1f} | {p99:.1f} | {error_percent:.2f} | "
            f"{'PASS' if ok else 'FAIL'} |"
        )
        if requests < 10_000:
            print(f"Warning: p99 at {users_from_path(path)} users may be unreliable (< 10,000 requests).")


if __name__ == "__main__":
    main()
