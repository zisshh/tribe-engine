import numpy as np
import pandas as pd
import pytest

from tribe_engine.calibrate import (
    MIN_REELS,
    benjamini_hochberg,
    correlate,
    verdict,
)


def test_benjamini_hochberg_matches_reference_values():
    # Sorted p = [.01, .03, .04, .20]; raw q = p * m / rank = [.04, .06, .0533, .20];
    # monotone from the top gives [.04, .0533, .0533, .20].
    p = np.array([0.01, 0.04, 0.03, 0.20])
    np.testing.assert_allclose(
        benjamini_hochberg(p), [0.04, 0.16 / 3, 0.16 / 3, 0.20]
    )


def test_benjamini_hochberg_never_exceeds_one():
    assert benjamini_hochberg(np.array([0.9, 0.95])).max() <= 1.0


def _data(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    ids = [f"r{i}" for i in range(n)]
    signal = rng.normal(size=n)
    features = pd.DataFrame(
        {"reel_id": ids, "a__mean": signal, "b__mean": rng.normal(size=n)}
    )
    metrics = pd.DataFrame({"reel_id": ids, "watch_time": signal * 2 + 1})
    return features, metrics


def test_correlate_finds_monotonic_relationship():
    # Arrange
    features, metrics = _data(30)

    # Act
    result = correlate(features, metrics)

    # Assert
    top = result.iloc[0]
    assert (top.feature, top.metric) == ("a__mean", "watch_time")
    assert top.rho == pytest.approx(1.0)
    assert top.q < 0.01
    assert top.n == 30


def test_correlate_only_uses_reels_present_in_both_tables():
    features, metrics = _data(30)
    result = correlate(features, metrics.iloc[:25])
    assert set(result.n) == {25}


def test_correlate_requires_reel_id_column():
    with pytest.raises(ValueError, match="reel_id"):
        correlate(pd.DataFrame({"a": [1]}), pd.DataFrame({"reel_id": ["x"]}))


def test_verdict_refuses_to_judge_small_samples():
    features, metrics = _data(MIN_REELS - 1)
    assert "Too few" in verdict(correlate(features, metrics))


def test_verdict_flags_candidate_signal():
    features, metrics = _data(40)
    assert "Candidate signal" in verdict(correlate(features, metrics))


def test_verdict_reports_no_signal_on_noise():
    rng = np.random.default_rng(1)
    ids = [f"r{i}" for i in range(40)]
    features = pd.DataFrame({"reel_id": ids, "a__mean": rng.normal(size=40)})
    metrics = pd.DataFrame({"reel_id": ids, "watch_time": rng.normal(size=40)})
    assert "No reliable signal" in verdict(correlate(features, metrics))
