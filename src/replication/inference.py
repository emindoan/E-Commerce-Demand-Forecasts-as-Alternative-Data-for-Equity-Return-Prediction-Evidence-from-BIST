"""Paired issuer-week loss comparisons with calendar-week dependence preserved."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def block_interval(
    dates: pd.Series,
    difference: np.ndarray,
    *,
    draws: int = 10_000,
    block_weeks: int = 4,
    seed: int = 20261129,
) -> tuple[float, float]:
    """Circular calendar blocks; retain every same-date issuer in each draw."""
    frame = pd.DataFrame({"week": pd.to_datetime(dates), "difference": difference})
    weekly = frame.groupby("week", sort=True).difference.agg(["sum", "size"])
    n = len(weekly)
    if n < block_weeks:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block_weeks))))
    indices = np.stack([(starts + offset) % n for offset in range(block_weeks)], axis=2)
    indices = indices.reshape(draws, -1)[:, :n]
    totals = weekly["sum"].to_numpy(float)
    counts = weekly["size"].to_numpy(float)
    estimates = totals[indices].sum(axis=1) / counts[indices].sum(axis=1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def hac_equal_loss_pvalue(weekly_difference: np.ndarray, *, lags: int = 4) -> float:
    """Two-sided normal Newey-West test of a zero weekly mean difference."""
    values = np.asarray(weekly_difference, dtype=float)
    if not np.isfinite(values).all() or len(values) < 2:
        raise ValueError("At least two finite calendar-week differences are required")
    centered = values - values.mean()
    n = len(values)
    variance = float(centered @ centered / n)
    for lag in range(1, min(lags, n - 1) + 1):
        variance += 2 * (1 - lag / (lags + 1)) * float(
            centered[lag:] @ centered[:-lag] / n
        )
    standard_error = np.sqrt(max(variance, 0.0) / n)
    if standard_error == 0:
        return 1.0 if values.mean() == 0 else 0.0
    return float(2 * norm.sf(abs(values.mean() / standard_error)))


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Adjust a prespecified family of related p values."""
    values = np.asarray(pvalues, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("p values must be a finite one-dimensional vector in [0, 1]")
    if not len(values):
        return values.copy()
    order = np.argsort(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1].clip(0, 1)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def paired_comparison(
    predictions: pd.DataFrame,
    *,
    population: str,
    baseline_block: str,
    challenger_block: str,
    estimator: str = "bayesian_ridge",
    draws: int = 10_000,
) -> dict[str, float | int | str]:
    """Compare two fitted specifications on identical issuer-week keys."""
    selected = predictions.loc[
        predictions.population.eq(population)
        & predictions.estimator.eq(estimator)
        & predictions.block.isin([baseline_block, challenger_block])
    ]
    keys = ["company_name", "week_start_date"]
    if selected.duplicated([*keys, "block"]).any():
        raise ValueError("Duplicate prediction for an issuer-week and model")
    wide = selected.pivot(index=keys, columns="block", values="prediction")
    if not {baseline_block, challenger_block}.issubset(wide):
        raise ValueError("Both model blocks must have predictions")
    if wide[[baseline_block, challenger_block]].isna().any().any():
        raise ValueError("Model predictions must use identical issuer-week rows")
    truth = selected.drop_duplicates(keys).set_index(keys).loc[wide.index]
    actual = truth.iloc[:, truth.columns.get_loc("actual")].to_numpy(float)
    baseline = wide[baseline_block].to_numpy(float)
    challenger = wide[challenger_block].to_numpy(float)
    differences = np.abs(actual - challenger) - np.abs(actual - baseline)
    dates = pd.Series(wide.index.get_level_values("week_start_date"))
    weekly = pd.DataFrame({"week": dates, "difference": differences}).groupby(
        "week", sort=True
    ).difference.mean().to_numpy(float)
    low, high = block_interval(dates, differences, draws=draws)
    return {
        "population": population, "baseline": baseline_block,
        "challenger": challenger_block, "estimator": estimator,
        "issuer_weeks": len(wide), "calendar_weeks": len(weekly),
        "mae_difference": float(differences.mean()),
        "block95_low": low, "block95_high": high,
        "hac_lags": 4, "hac_two_sided_p": hac_equal_loss_pvalue(weekly),
    }
