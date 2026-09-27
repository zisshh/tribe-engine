"""File-level workflow: scan outputs -> features -> reports -> calibration."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from tribe_engine.calibrate import correlate, verdict
from tribe_engine.features import (
    MIN_LIBRARY_REELS,
    group_timeseries,
    load_prediction,
    relative_to_library,
    summarize,
)
from tribe_engine.report import build_messages, library_comparison

PREDS_FILE = "preds.npz"
WORDS_FILE = "words.csv"
TIMESERIES_FILE = "timeseries.csv"
FEATURES_FILE = "features.csv"
REPORT_FILE = "report.md"
CALIBRATION_FILE = "calibration.csv"


def analyze_outputs(
    outputs: Path, groups: Mapping[str, np.ndarray]
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Summarise every scanned reel; returns (features, skipped reel -> reason)."""
    reel_dirs = sorted(path.parent for path in outputs.glob(f"*/{PREDS_FILE}"))
    if not reel_dirs:
        raise FileNotFoundError(
            f"No scan results in {outputs}. Run `tribe scan` first."
        )
    rows, skipped = [], {}
    for reel_dir in reel_dirs:
        preds, starts = load_prediction(reel_dir / PREDS_FILE)
        timeseries = group_timeseries(preds, groups, starts)
        try:
            summary = summarize(timeseries)
        except ValueError as exc:
            skipped[reel_dir.name] = str(exc)
            continue
        timeseries.to_csv(reel_dir / TIMESERIES_FILE)
        rows.append({"reel_id": reel_dir.name, **summary})
    features = pd.DataFrame(rows)
    features.to_csv(outputs / FEATURES_FILE, index=False)
    return features, skipped


def report_inputs(outputs: Path, reel_id: str) -> tuple[list[dict[str, str]], str]:
    """Qwen prompt for one analysed reel + the code-written comparison section."""
    reel_dir = outputs / reel_id
    timeseries_path = reel_dir / TIMESERIES_FILE
    features_path = outputs / FEATURES_FILE
    if not timeseries_path.exists() or not features_path.exists():
        raise FileNotFoundError(
            f"No analysis for {reel_id}. Run `tribe analyze` first."
        )
    timeseries = pd.read_csv(timeseries_path, index_col=0)
    features = pd.read_csv(features_path, dtype={"reel_id": str})
    row = features[features["reel_id"] == reel_id]
    if row.empty:
        raise ValueError(f"{reel_id} is not in {features_path}")
    summary = row.drop(columns="reel_id").iloc[0].to_dict()
    library = features[features["reel_id"] != reel_id].drop(columns="reel_id")
    z_scores = (
        relative_to_library(summary, library)
        if len(library) >= MIN_LIBRARY_REELS
        else None
    )
    messages = build_messages(
        reel_id, timeseries, summary, z_scores, read_words(reel_dir)
    )
    return messages, library_comparison(z_scores)


def run_calibration(outputs: Path, metrics_path: Path) -> tuple[pd.DataFrame, str]:
    """Correlate features with real metrics; writes calibration.csv."""
    features = pd.read_csv(outputs / FEATURES_FILE, dtype={"reel_id": str})
    metrics = pd.read_csv(metrics_path, dtype={"reel_id": str})
    result = correlate(features, metrics)
    result.to_csv(outputs / CALIBRATION_FILE, index=False)
    return result, verdict(result)


def read_words(reel_dir: Path) -> pd.DataFrame:
    path = reel_dir / WORDS_FILE
    if not path.exists():
        return pd.DataFrame(columns=["text", "start"])
    return pd.read_csv(path)
