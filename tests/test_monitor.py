import pandas as pd

from velov.monitor import create_drift_report


def test_drift_report_treats_station_ids_as_categories(tmp_path):
    reference = pd.DataFrame(
        {
            "station_id": [str(index % 20) for index in range(200)],
            "temperature": [10.0 + index % 13 for index in range(200)],
        }
    )
    current = pd.DataFrame(
        {
            "station_id": [str(index % 20) for index in range(200)],
            "temperature": [-10.0 + index % 13 for index in range(200)],
        }
    )

    result = create_drift_report(reference, current, tmp_path / "drift.html")

    assert result["drifted_columns"] >= 1
    assert "temperature" in result["drifted_features"]
    assert (tmp_path / "drift.html").stat().st_size > 0
