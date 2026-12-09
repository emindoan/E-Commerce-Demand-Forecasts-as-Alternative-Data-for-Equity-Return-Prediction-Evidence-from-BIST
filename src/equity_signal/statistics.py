"""Cross-sectional signal tests with time-series robust inference."""

from __future__ import annotations

from math import erf, sqrt

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.equity_signal.contracts import require_columns


def newey_west_mean_test(values: pd.Series | np.ndarray, lags: int = 4) -> dict[str, float]:
    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    count = len(sample)
    if count < 3:
        return {"mean": np.nan, "standard_error": np.nan, "t_stat": np.nan, "n": count}
    lags = min(max(int(lags), 0), count - 1)
    residual = sample - sample.mean()
    long_run_variance = float(residual @ residual / count)
    for lag in range(1, lags + 1):
        covariance = float(residual[lag:] @ residual[:-lag] / count)
        long_run_variance += 2.0 * (1.0 - lag / (lags + 1.0)) * covariance
    standard_error = sqrt(max(long_run_variance, 0.0) / count)
    t_stat = sample.mean() / standard_error if standard_error > 0 else np.nan
    return {
        "mean": float(sample.mean()),
        "standard_error": float(standard_error),
        "t_stat": float(t_stat),
        "n": count,
    }


def weekly_information_coefficients(
    panel: pd.DataFrame,
    signal_column: str,
    return_column: str = "forward_return",
    date_column: str = "week_start_date",
    min_companies: int = 3,
) -> pd.DataFrame:
    require_columns(panel, [date_column, signal_column, return_column], "IC panel")
    rows = []
    for date, group in panel.groupby(date_column, observed=True, sort=True):
        sample = group[[signal_column, return_column]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if len(sample) < min_companies or sample[signal_column].nunique() < 2:
            continue
        spearman = spearmanr(sample[signal_column], sample[return_column]).statistic
        pearson = pearsonr(sample[signal_column], sample[return_column]).statistic
        rows.append(
            {
                date_column: date,
                "companies": len(sample),
                "spearman_ic": float(spearman),
                "pearson_ic": float(pearson),
            }
        )
    return pd.DataFrame(rows)


def summarize_information_coefficients(
    ic: pd.DataFrame,
    hac_lags: int = 4,
) -> pd.DataFrame:
    if ic.empty:
        return pd.DataFrame(
            columns=["metric", "mean", "median", "standard_error", "t_stat", "n", "ic_ir"]
        )
    rows = []
    for column in ("spearman_ic", "pearson_ic"):
        test = newey_west_mean_test(ic[column], lags=hac_lags)
        standard_deviation = ic[column].std(ddof=1)
        rows.append(
            {
                "metric": column,
                **test,
                "median": float(ic[column].median()),
                "ic_ir": float(ic[column].mean() / standard_deviation)
                if standard_deviation > 0
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def quantile_return_sorts(
    panel: pd.DataFrame,
    signal_column: str,
    return_column: str = "forward_return",
    date_column: str = "week_start_date",
    requested_quantiles: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_columns(panel, [date_column, signal_column, return_column], "sort panel")
    assigned = []
    for _, group in panel.groupby(date_column, observed=True, sort=True):
        sample = group.dropna(subset=[signal_column, return_column]).copy()
        bins = min(requested_quantiles, len(sample), sample[signal_column].nunique())
        if bins < 2:
            continue
        ranks = sample[signal_column].rank(method="first")
        sample["quantile"] = pd.qcut(ranks, q=bins, labels=False) + 1
        sample["quantile_count"] = bins
        assigned.append(sample)
    if not assigned:
        return pd.DataFrame(), pd.DataFrame()
    observations = pd.concat(assigned, ignore_index=True)
    returns = (
        observations.groupby([date_column, "quantile"], observed=True)[return_column]
        .mean()
        .rename("quantile_return")
        .reset_index()
    )
    spread_rows = []
    for date, group in returns.groupby(date_column, observed=True):
        low = group.loc[group["quantile"] == group["quantile"].min(), "quantile_return"].iloc[0]
        high = group.loc[group["quantile"] == group["quantile"].max(), "quantile_return"].iloc[0]
        spread_rows.append({date_column: date, "high_minus_low": high - low})
    return returns, pd.DataFrame(spread_rows)


def _cross_section_design(
    group: pd.DataFrame,
    signal_column: str,
    controls: list[str],
    sector_column: str | None,
) -> tuple[np.ndarray, list[str]]:
    numeric = [signal_column, *controls]
    columns = []
    names = ["intercept"]
    for column in numeric:
        values = pd.to_numeric(group[column], errors="coerce").to_numpy(float)
        standard_deviation = np.std(values, ddof=0)
        if standard_deviation <= 1e-12:
            values = np.zeros(len(values))
        else:
            values = (values - np.mean(values)) / standard_deviation
        columns.append(values)
        names.append(column)
    design = np.column_stack([np.ones(len(group)), *columns])
    if sector_column:
        dummies = pd.get_dummies(group[sector_column].astype(str), prefix="sector", drop_first=True, dtype=float)
        if len(dummies.columns):
            design = np.column_stack([design, dummies.to_numpy(float)])
            names.extend(dummies.columns.tolist())
    return design, names


def fama_macbeth_regression(
    panel: pd.DataFrame,
    signal_column: str,
    controls: list[str] | None = None,
    *,
    return_column: str = "forward_return",
    date_column: str = "week_start_date",
    sector_column: str | None = "sector",
    hac_lags: int = 4,
    min_residual_degrees: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    controls = list(controls or [])
    required = [date_column, return_column, signal_column, *controls]
    if sector_column:
        required.append(sector_column)
    require_columns(panel, required, "Fama-MacBeth panel")
    coefficient_rows = []
    for date, group in panel.groupby(date_column, observed=True, sort=True):
        sample = group[required].replace([np.inf, -np.inf], np.nan).dropna()
        if len(sample) < 3:
            continue
        design, names = _cross_section_design(
            sample, signal_column, controls, sector_column
        )
        if len(sample) < design.shape[1] + min_residual_degrees:
            continue
        coefficients, _, rank, _ = np.linalg.lstsq(
            design, sample[return_column].to_numpy(float), rcond=None
        )
        if rank < design.shape[1]:
            continue
        coefficient_rows.append(
            {date_column: date, **dict(zip(names, coefficients, strict=True))}
        )
    coefficients = pd.DataFrame(coefficient_rows)
    if coefficients.empty:
        return coefficients, pd.DataFrame()
    summary = []
    for column in coefficients.columns:
        if column == date_column:
            continue
        summary.append({"coefficient": column, **newey_west_mean_test(coefficients[column], hac_lags)})
    return coefficients, pd.DataFrame(summary)


def factor_alpha_regression(
    portfolio_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    factor_columns: list[str],
    *,
    date_column: str = "entry_date",
    return_column: str = "net_return",
    hac_lags: int = 4,
) -> pd.DataFrame:
    require_columns(portfolio_returns, [date_column, return_column], "portfolio returns")
    require_columns(factor_returns, [date_column, *factor_columns], "factor returns")
    merged = portfolio_returns[[date_column, return_column]].merge(
        factor_returns[[date_column, *factor_columns]],
        on=date_column,
        how="inner",
        validate="one_to_one",
    ).dropna()
    if len(merged) <= len(factor_columns) + 2:
        return pd.DataFrame()
    design = np.column_stack(
        [np.ones(len(merged)), merged[factor_columns].to_numpy(float)]
    )
    outcome = merged[return_column].to_numpy(float)
    coefficients = np.linalg.lstsq(design, outcome, rcond=None)[0]
    residual = outcome - design @ coefficients
    # Newey-West sandwich covariance for the time-series regression.
    scores = design * residual[:, None]
    meat = scores.T @ scores
    lags = min(max(hac_lags, 0), len(merged) - 1)
    for lag in range(1, lags + 1):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1.0 - lag / (lags + 1.0)) * (cross + cross.T)
    inverse = np.linalg.pinv(design.T @ design)
    covariance = inverse @ meat @ inverse
    standard_errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    names = ["alpha", *factor_columns]
    return pd.DataFrame(
        {
            "coefficient": names,
            "estimate": coefficients,
            "standard_error": standard_errors,
            "t_stat": np.divide(
                coefficients,
                standard_errors,
                out=np.full_like(coefficients, np.nan),
                where=standard_errors > 0,
            ),
            "observations": len(merged),
        }
    )


def benjamini_hochberg(p_values: pd.Series | np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0.0, 1.0)
    output = np.empty_like(adjusted)
    output[order] = adjusted
    return output


def normal_two_sided_p_value(t_stat: float) -> float:
    return 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(t_stat) / sqrt(2.0))))
