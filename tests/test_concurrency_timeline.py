import json

from scripts.analysis.concurrency import write_concurrency_timeline


def test_observed_concurrency_comes_from_measured_windows(tmp_path):
    summary = write_concurrency_timeline([
        {"trace": "a", "measured_start_unix": 10.0, "measured_end_unix": 20.0},
        {"trace": "b", "measured_start_unix": 12.0, "measured_end_unix": 15.0},
        {"trace": "c", "measured_start_unix": 21.0, "measured_end_unix": 25.0},
    ], tmp_path)
    assert summary["peak_active_sessions"] == 2
    assert summary["measured_sessions"] == 3
    assert round(summary["mean_active_sessions"], 3) == round(17 / 15, 3)

    written = json.loads((tmp_path / "observed_concurrency.json").read_text(encoding="utf-8"))
    assert written["intervals"] == summary["intervals"]
    assert [interval["active_sessions"] for interval in written["intervals"]] == [1, 2, 1, 0, 1]
    assert round(sum(interval["duration_s"] for interval in written["intervals"]), 6) == 15.0


def test_sessions_without_a_usable_window_are_reported_not_counted(tmp_path):
    summary = write_concurrency_timeline([
        {"trace": "a", "measured_start_unix": 10.0, "measured_end_unix": 20.0},
        {"trace": "b"},
        {"trace": "c", "measured_start_unix": 30.0, "measured_end_unix": 30.0},
    ], tmp_path)
    assert summary["missing_session_windows"] == ["b", "c"]
    assert summary["measured_sessions"] == 1
    assert summary["peak_active_sessions"] == 1
