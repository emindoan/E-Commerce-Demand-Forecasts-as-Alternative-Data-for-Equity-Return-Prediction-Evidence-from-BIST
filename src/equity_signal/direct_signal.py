"""Direct week-over-week demand-forecast direction diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact, pearsonr, spearmanr

from src.equity_signal.contracts import (
    DataContractError,
    require_columns,
    require_unique,
)


def construct_direct_forecast_signal(
    panel: pd.DataFrame,
    *,
    company_column: str = "ticker",
    date_column: str = "week_start_date",
    forecast_column: str = "forecast_revenue",
    return_column: str = "forward_return",
) -> pd.DataFrame:
    """Compare each company forecast with its immediately preceding forecast."""

    require_columns(
        panel,
        [company_column, date_column, forecast_column, return_column],
        "direct forecast-direction panel",
    )
    require_unique(
        panel,
        [company_column, date_column],
        "direct forecast-direction panel",
    )
    data = panel.copy().sort_values(
        [company_column, date_column], ignore_index=True
    )
    forecast = pd.to_numeric(data[forecast_column], errors="coerce")
    returns = pd.to_numeric(data[return_column], errors="coerce")
    if not np.isfinite(forecast).all() or (forecast <= 0).any():
        raise DataContractError(f"{forecast_column} must be finite and positive")
    if not np.isfinite(returns).all():
        raise DataContractError(f"{return_column} must be finite")
    data[forecast_column] = forecast
    data[return_column] = returns

    data["previous_forecast_revenue"] = data.groupby(
        company_column, observed=True
    )[forecast_column].shift(1)
    data["direct_forecast_change"] = (
        data[forecast_column] / data["previous_forecast_revenue"] - 1.0
    )
    data = data.dropna(subset=["direct_forecast_change"]).copy()
    data["demand_up"] = data["direct_forecast_change"].gt(0.0)
    data["stock_up"] = data[return_column].gt(0.0)
    data["direction_match"] = data["demand_up"].eq(data["stock_up"])
    return data.sort_values([date_column, company_column], ignore_index=True)


def summarize_direct_forecast_signal(
    panel: pd.DataFrame,
    *,
    company_column: str = "ticker",
    date_column: str = "week_start_date",
    return_column: str = "forward_return",
    risk_free_column: str = "risk_free_return",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return overall, company-level, and two-by-two direction summaries."""

    required = [
        company_column,
        date_column,
        "direct_forecast_change",
        "demand_up",
        "stock_up",
        "direction_match",
        return_column,
        risk_free_column,
    ]
    require_columns(panel, required, "direct forecast-direction signal")
    if panel.empty:
        raise ValueError("Direct forecast-direction signal has no observations")

    data = panel.copy()
    data["stock_excess_over_cash"] = (
        pd.to_numeric(data[return_column], errors="coerce")
        - pd.to_numeric(data[risk_free_column], errors="coerce")
    )
    numeric = data[
        ["direct_forecast_change", return_column, "stock_excess_over_cash"]
    ].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise DataContractError("Direct signal summary inputs must be finite")

    contingency = pd.crosstab(
        data["demand_up"], data["stock_up"], dropna=False
    ).reindex(index=[False, True], columns=[False, True], fill_value=0)
    contingency.index = ["demand_down", "demand_up"]
    contingency.columns = ["stock_down", "stock_up"]
    contingency = contingency.rename_axis("demand_direction").reset_index()
    table = contingency[["stock_down", "stock_up"]].to_numpy(int)
    fisher = fisher_exact(table)
    matches = int(data["direction_match"].sum())
    binomial = binomtest(matches, len(data), p=0.5, alternative="two-sided")
    pearson = pearsonr(data["direct_forecast_change"], data[return_column])
    spearman = spearmanr(data["direct_forecast_change"], data[return_column])

    demand_up = data["demand_up"]
    up_sample = data.loc[demand_up]
    down_sample = data.loc[~demand_up]
    overall = pd.DataFrame(
        [
            {
                "observations": len(data),
                "weeks": data[date_column].nunique(),
                "companies": data[company_column].nunique(),
                "demand_up_observations": int(demand_up.sum()),
                "demand_down_observations": int((~demand_up).sum()),
                "direction_matches": matches,
                "directional_accuracy": float(data["direction_match"].mean()),
                "directional_accuracy_binomial_p_value": float(binomial.pvalue),
                "stock_up_given_demand_up": float(up_sample["stock_up"].mean()),
                "stock_up_given_demand_down": float(down_sample["stock_up"].mean()),
                "stock_up_probability_difference": float(
                    up_sample["stock_up"].mean()
                    - down_sample["stock_up"].mean()
                ),
                "mean_return_given_demand_up": float(up_sample[return_column].mean()),
                "mean_return_given_demand_down": float(
                    down_sample[return_column].mean()
                ),
                "conditional_return_spread": float(
                    up_sample[return_column].mean()
                    - down_sample[return_column].mean()
                ),
                "mean_cash_excess_given_demand_up": float(
                    up_sample["stock_excess_over_cash"].mean()
                ),
                "mean_cash_excess_given_demand_down": float(
                    down_sample["stock_excess_over_cash"].mean()
                ),
                "fisher_odds_ratio": float(fisher.statistic),
                "fisher_two_sided_p_value": float(fisher.pvalue),
                "pearson_correlation": float(pearson.statistic),
                "pearson_p_value": float(pearson.pvalue),
                "spearman_correlation": float(spearman.statistic),
                "spearman_p_value": float(spearman.pvalue),
            }
        ]
    )
    company = (
        data.groupby(company_column, observed=True)
        .agg(
            observations=("direction_match", "size"),
            demand_up_rate=("demand_up", "mean"),
            stock_up_rate=("stock_up", "mean"),
            directional_accuracy=("direction_match", "mean"),
            mean_forecast_change=("direct_forecast_change", "mean"),
            mean_forward_return=(return_column, "mean"),
        )
        .reset_index()
    )
    return overall, company, contingency
