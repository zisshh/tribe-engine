"""Check whether brain-response features track real Instagram performance.

This is the gate: until features correlate with your own reels' metrics,
brain scores should not be used to choose what to post.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ID_COLUMN = "reel_id"
MIN_REELS = 20
MIN_ABS_RHO = 0.3
MAX_Q = 0.10
MIN_PAIR_SIZE = 3


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """False-discovery-rate adjusted p-values (q-values)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    monotone = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(monotone, 1.0)
    return q


def correlate(features: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of every feature with every metric, FDR-corrected."""
    for name, table in (("features", features), ("metrics", metrics)):
        if ID_COLUMN not in table.columns:
            raise ValueError(f"{name} table needs a '{ID_COLUMN}' column")
    feature_cols = _numeric_columns(features)
    metric_cols = _numeric_columns(metrics)
    overlap = set(feature_cols) & set(metric_cols)
    if overlap:
        raise ValueError(f"Metric columns clash with feature names: {sorted(overlap)}")

    merged = features.merge(metrics, on=ID_COLUMN, how="inner")
    rows = []
    for feature in feature_cols:
        for metric in metric_cols:
            pair = merged[[feature, metric]].dropna()
            if len(pair) < MIN_PAIR_SIZE or (pair.nunique() < 2).any():
                continue
            rho, p = spearmanr(pair[feature], pair[metric])
            if np.isfinite(p):
                rows.append(
                    {"feature": feature, "metric": metric, "n": len(pair),
                     "rho": float(rho), "p": float(p)}
                )
    result = pd.DataFrame(rows, columns=["feature", "metric", "n", "rho", "p"])
    result = result.assign(q=benjamini_hochberg(result["p"].to_numpy()))
    order = result.assign(abs_rho=result["rho"].abs())
    order = order.sort_values(["q", "abs_rho"], ascending=[True, False])
    return order.drop(columns="abs_rho").reset_index(drop=True)


def verdict(result: pd.DataFrame) -> str:
    """One-line, plain-English decision from a correlate() table."""
    if result.empty:
        return (
            "No usable data: check that reel_id values match between "
            "features.csv and your metrics file."
        )
    n = int(result["n"].max())
    if n < MIN_REELS:
        return (
            f"Too few reels ({n}). Need at least {MIN_REELS} with metrics "
            "before trusting any correlation."
        )
    hits = result[(result["q"] <= MAX_Q) & (result["rho"].abs() >= MIN_ABS_RHO)]
    if hits.empty:
        return (
            f"No reliable signal across {len(result)} feature/metric pairs "
            f"(n={n}). Brain scores do not track your results yet; do not use "
            "them to pick reels."
        )
    best = hits.iloc[0]
    return (
        f"Candidate signal: {len(hits)} pair(s) pass q<={MAX_Q} and "
        f"|rho|>={MIN_ABS_RHO}. Strongest: {best.feature} vs {best.metric} "
        f"(rho={best.rho:+.2f}, n={int(best.n)}). Re-test on your next "
        f"{MIN_REELS} reels before relying on it."
    )


def _numeric_columns(table: pd.DataFrame) -> list[str]:
    numeric = table.select_dtypes(include="number").columns
    return [column for column in numeric if column != ID_COLUMN]
