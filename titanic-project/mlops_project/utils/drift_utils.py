"""Shared utilities for drift analytics and reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_psi(expected: pd.Series, actual: pd.Series, buckets: int = 10) -> float:
    """Compute Population Stability Index for a single feature."""

    expected = expected.dropna()
    actual = actual.dropna()
    if expected.empty or actual.empty:
        return 0.0

    quantiles = np.linspace(0, 1, buckets + 1)
    bins = np.quantile(expected, quantiles)
    bins = np.unique(bins)
    if len(bins) < 2:
        return 0.0

    expected_counts, _ = np.histogram(expected, bins=bins)
    actual_counts, _ = np.histogram(actual, bins=bins)

    expected_percents = expected_counts / max(expected_counts.sum(), 1)
    actual_percents = actual_counts / max(actual_counts.sum(), 1)

    psi = np.sum(
        (expected_percents - actual_percents)
        * np.log((expected_percents + 1e-6) / (actual_percents + 1e-6))
    )
    return float(psi)


def ks_test(expected: pd.Series, actual: pd.Series) -> float:
    """Run a KS test and return the p-value."""

    if expected.dropna().empty or actual.dropna().empty:
        return 1.0
    return float(stats.ks_2samp(expected, actual).pvalue)


def mean_std_diff(expected: pd.Series, actual: pd.Series) -> float:
    """Measure the relative mean/std drift for a feature."""

    expected = expected.dropna()
    actual = actual.dropna()
    if expected.empty or actual.empty:
        return 0.0

    mean_diff = abs(expected.mean() - actual.mean()) / (expected.std() + 1e-6)
    std_diff = abs(expected.std() - actual.std()) / (expected.std() + 1e-6)
    return float((mean_diff + std_diff) / 2)


def plot_feature_histogram(
    expected: pd.Series, actual: pd.Series, output_path: Path, title: str
) -> Path:
    """Save a histogram comparison for a feature."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.hist(expected.dropna(), bins=30, alpha=0.5, label="reference")
    plt.hist(actual.dropna(), bins=30, alpha=0.5, label="production")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    return output_path


def summarize_numeric_drift(expected: pd.DataFrame, actual: pd.DataFrame) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute PSI and KS metrics for each numeric feature."""

    psi_scores = {}
    ks_scores = {}
    for column in expected.columns:
        psi_scores[column] = compute_psi(expected[column], actual[column])
        ks_scores[column] = ks_test(expected[column], actual[column])
    return psi_scores, ks_scores
