"""Turn raw TRIBE v2 predictions into per-group time series and reel summaries."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from tribe_engine.regions import N_VERTICES

DEFAULT_HOOK_SECONDS = 5
MIN_SECONDS = 3
MIN_LIBRARY_REELS = 5


def load_prediction(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a scan result written by the Modal app: (preds, segment starts)."""
    with np.load(path) as data:
        return data["preds"], data["starts"]


def group_timeseries(
    preds: np.ndarray, groups: Mapping[str, np.ndarray], starts: np.ndarray
) -> pd.DataFrame:
    """Average vertices within each group, one row per predicted second."""
    if preds.ndim != 2 or preds.shape[1] != N_VERTICES:
        raise ValueError(
            f"Expected predictions shaped (seconds, {N_VERTICES}), got {preds.shape}"
        )
    if len(starts) != preds.shape[0]:
        raise ValueError(
            f"starts has {len(starts)} entries but predictions have "
            f"{preds.shape[0]} rows"
        )
    columns = {name: preds[:, indices].mean(axis=1) for name, indices in groups.items()}
    index = pd.Index(np.asarray(starts, dtype=float), name="second")
    return pd.DataFrame(columns, index=index)


def summarize(
    timeseries: pd.DataFrame, hook_seconds: float = DEFAULT_HOOK_SECONDS
) -> dict[str, float]:
    """Whole-reel features per group: mean, peak, hook, slope, late-vs-early."""
    if len(timeseries) < MIN_SECONDS:
        raise ValueError(
            f"Need at least {MIN_SECONDS} seconds of predictions, "
            f"got {len(timeseries)}"
        )
    seconds = timeseries.index.to_numpy(dtype=float)
    third = len(timeseries) // 3
    summary: dict[str, float] = {}
    for group in timeseries.columns:
        values = timeseries[group].to_numpy(dtype=float)
        hook = values[seconds < hook_seconds]
        summary |= {
            f"{group}__mean": float(values.mean()),
            f"{group}__peak": float(values.max()),
            f"{group}__peak_time": float(seconds[values.argmax()]),
            f"{group}__hook_mean": float(hook.mean()) if hook.size else float("nan"),
            f"{group}__slope": float(np.polyfit(seconds, values, 1)[0]),
            f"{group}__late_vs_early": float(
                values[-third:].mean() - values[:third].mean()
            ),
        }
    return summary


def relative_to_library(
    summary: Mapping[str, float], library: pd.DataFrame
) -> dict[str, float]:
    """Z-score a reel's features against the creator's own past reels."""
    if len(library) < MIN_LIBRARY_REELS:
        raise ValueError(
            f"Library needs at least {MIN_LIBRARY_REELS} reels for comparison, "
            f"has {len(library)}"
        )
    z_scores = {}
    for key, value in summary.items():
        if key not in library.columns:
            continue
        column = library[key].astype(float)
        std = column.std(ddof=1)
        z_scores[key] = (
            0.0
            if not np.isfinite(std) or std == 0
            else float((value - column.mean()) / std)
        )
    return z_scores
