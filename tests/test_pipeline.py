import numpy as np
import pandas as pd
import pytest

from tribe_engine.pipeline import (
    CALIBRATION_FILE,
    FEATURES_FILE,
    TIMESERIES_FILE,
    analyze_outputs,
    report_inputs,
    run_calibration,
)
from tribe_engine.regions import N_VERTICES

GROUPS = {"visual": np.arange(0, 100), "auditory": np.arange(100, 200)}


def _write_scan(outputs, reel_id: str, n_seconds: int, level: float, words=True):
    reel_dir = outputs / reel_id
    reel_dir.mkdir(parents=True)
    preds = np.full((n_seconds, N_VERTICES), level, dtype=np.float32)
    preds[:, :100] += np.linspace(0, 1, n_seconds)[:, None]
    np.savez_compressed(
        reel_dir / "preds.npz", preds=preds, starts=np.arange(float(n_seconds))
    )
    if words:
        pd.DataFrame(
            {"text": ["hello", "world"], "start": [0.1, 1.2], "duration": [0.3, 0.3]}
        ).to_csv(reel_dir / "words.csv", index=False)


def test_analyze_writes_features_and_timeseries(tmp_path):
    # Arrange
    _write_scan(tmp_path, "reel-a", 6, 0.1)
    _write_scan(tmp_path, "reel-b", 6, 0.2)

    # Act
    features, skipped = analyze_outputs(tmp_path, GROUPS)

    # Assert
    assert list(features.reel_id) == ["reel-a", "reel-b"]
    assert skipped == {}
    assert (tmp_path / FEATURES_FILE).exists()
    assert (tmp_path / "reel-a" / TIMESERIES_FILE).exists()
    assert features.loc[1, "auditory__mean"] == pytest.approx(0.2)


def test_analyze_skips_reels_that_are_too_short(tmp_path):
    _write_scan(tmp_path, "long", 6, 0.1)
    _write_scan(tmp_path, "short", 2, 0.1)

    features, skipped = analyze_outputs(tmp_path, GROUPS)

    assert list(features.reel_id) == ["long"]
    assert "at least 3" in skipped["short"]


def test_analyze_explains_when_nothing_was_scanned(tmp_path):
    with pytest.raises(FileNotFoundError, match="tribe scan"):
        analyze_outputs(tmp_path, GROUPS)


def test_report_messages_include_transcript_and_skip_z_for_small_library(tmp_path):
    # Arrange
    _write_scan(tmp_path, "reel-a", 6, 0.1)
    _write_scan(tmp_path, "reel-b", 6, 0.2)
    analyze_outputs(tmp_path, GROUPS)

    # Act
    messages, appendix = report_inputs(tmp_path, "reel-a")

    # Assert
    assert "hello" in messages[1]["content"]
    assert "at least 5" in appendix


def test_report_messages_use_library_z_scores_once_enough_reels(tmp_path):
    for i in range(6):
        _write_scan(tmp_path, f"reel-{i}", 6, 0.1 * i)
    analyze_outputs(tmp_path, GROUPS)

    messages, appendix = report_inputs(tmp_path, "reel-0")

    assert "Compared with the creator's other reels" in messages[1]["content"]
    assert "## Compared to your other reels" in appendix


def test_report_messages_work_without_transcript(tmp_path):
    _write_scan(tmp_path, "silent", 6, 0.1, words=False)
    analyze_outputs(tmp_path, GROUPS)
    messages, _ = report_inputs(tmp_path, "silent")
    assert messages[1]["content"].startswith("Reel: silent")


def test_report_messages_require_analysis_first(tmp_path):
    _write_scan(tmp_path, "reel-a", 6, 0.1)
    with pytest.raises(FileNotFoundError, match="tribe analyze"):
        report_inputs(tmp_path, "reel-a")


def test_run_calibration_writes_results_and_verdict(tmp_path):
    # Arrange
    for i in range(4):
        _write_scan(tmp_path, f"reel-{i}", 6, 0.1 * i)
    analyze_outputs(tmp_path, GROUPS)
    metrics = tmp_path / "metrics.csv"
    pd.DataFrame(
        {"reel_id": [f"reel-{i}" for i in range(4)], "views": [10, 20, 30, 40]}
    ).to_csv(metrics, index=False)

    # Act
    result, text = run_calibration(tmp_path, metrics)

    # Assert
    assert (tmp_path / CALIBRATION_FILE).exists()
    assert "Too few reels" in text
    assert set(result.metric) == {"views"}
