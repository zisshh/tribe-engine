import numpy as np
import pandas as pd
import pytest

from tribe_engine.features import (
    group_timeseries,
    load_prediction,
    relative_to_library,
    summarize,
)
from tribe_engine.regions import N_VERTICES


def _preds(n_seconds: int, fill) -> np.ndarray:
    preds = np.zeros((n_seconds, N_VERTICES), dtype=np.float32)
    for t in range(n_seconds):
        preds[t, :10] = fill(t)
    return preds


def test_group_timeseries_averages_vertices_per_second():
    # Arrange
    preds = _preds(3, lambda t: t + 1.0)
    groups = {"a": np.arange(0, 10), "b": np.arange(10, 20)}

    # Act
    ts = group_timeseries(preds, groups, starts=np.array([0.0, 1.0, 2.0]))

    # Assert
    assert list(ts.index) == [0.0, 1.0, 2.0]
    np.testing.assert_allclose(ts["a"], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(ts["b"], [0.0, 0.0, 0.0])


def test_group_timeseries_rejects_wrong_vertex_count():
    with pytest.raises(ValueError, match="20484"):
        group_timeseries(np.zeros((3, 100)), {"a": np.arange(3)}, np.arange(3.0))


def test_group_timeseries_rejects_misaligned_starts():
    with pytest.raises(ValueError, match="starts"):
        group_timeseries(_preds(3, float), {"a": np.arange(3)}, np.arange(2.0))


def test_summarize_reports_peak_hook_slope_and_late_vs_early():
    # Arrange: activation rises for 4s then fades
    values = [0.0, 1.0, 2.0, 3.0, 2.0, 1.0]
    ts = pd.DataFrame({"a": values}, index=np.arange(6.0))

    # Act
    s = summarize(ts, hook_seconds=3)

    # Assert
    assert s["a__peak"] == 3.0
    assert s["a__peak_time"] == 3.0
    assert s["a__hook_mean"] == pytest.approx(1.0)
    assert s["a__mean"] == pytest.approx(1.5)
    assert s["a__late_vs_early"] == pytest.approx(1.5 - 0.5)
    assert "a__slope" in s


def test_summarize_rejects_clips_shorter_than_three_seconds():
    with pytest.raises(ValueError, match="at least 3"):
        summarize(pd.DataFrame({"a": [1.0, 2.0]}, index=[0.0, 1.0]))


def test_relative_to_library_returns_z_scores():
    # Arrange
    library = pd.DataFrame({"a__mean": [1.0, 2.0, 3.0, 4.0, 5.0]})

    # Act
    z = relative_to_library({"a__mean": 3.0 + library["a__mean"].std()}, library)

    # Assert
    assert z["a__mean"] == pytest.approx(1.0)


def test_relative_to_library_treats_constant_feature_as_zero():
    library = pd.DataFrame({"a__mean": [2.0] * 5})
    assert relative_to_library({"a__mean": 9.0}, library)["a__mean"] == 0.0


def test_relative_to_library_requires_minimum_library_size():
    library = pd.DataFrame({"a__mean": [1.0, 2.0]})
    with pytest.raises(ValueError, match="at least 5"):
        relative_to_library({"a__mean": 1.0}, library)


def test_load_prediction_reads_scan_output(tmp_path):
    # Arrange
    preds = _preds(4, float)
    np.savez_compressed(tmp_path / "preds.npz", preds=preds, starts=np.arange(4.0))

    # Act
    loaded, starts = load_prediction(tmp_path / "preds.npz")

    # Assert
    np.testing.assert_array_equal(loaded, preds)
    np.testing.assert_array_equal(starts, np.arange(4.0))
