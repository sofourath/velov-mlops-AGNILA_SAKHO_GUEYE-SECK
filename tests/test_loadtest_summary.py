import json

from loadtest.summary import locust_json_result


def test_locust_json_result_uses_exact_counts_and_percentiles(tmp_path):
    path = tmp_path / "u25_summary.json"
    path.write_text(
        json.dumps(
            {
                "requests": 120,
                "failures": 3,
                "requests_per_second": 4.5,
                "p50_ms": 100,
                "p95_ms": 240,
                "p99_ms": 400,
            }
        ),
        encoding="utf-8",
    )

    requests, throughput, latencies, error_percent = locust_json_result(path)

    assert requests == 120
    assert throughput == 4.5
    assert latencies == [100, 240, 400]
    assert error_percent == 2.5
