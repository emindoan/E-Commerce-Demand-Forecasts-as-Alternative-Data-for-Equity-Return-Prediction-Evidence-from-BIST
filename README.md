# Demand Forecasting and Stock Return Replication

This repository implements the model design in *Thesis_Stock_Prediction_BIR_Format*: weekly SKU demand forecasting, company-level e-commerce signals, and matched issuer return forecasts. The `data/` directory is empty. Supply licensed data and any fitted model artifacts locally; generated predictions, metrics, and model files stay outside Git.

## Code map

| Path | Role |
| --- | --- |
| `src/models/` | SKU hurdle, Bayesian, tree, TabNet, and transformer models; company demand challengers |
| `src/training/`, `src/evaluation/` | Expanding temporal validation, fitting, and demand scoring |
| `src/replication/` | Frozen forecast splice, company signals, close-return alignment, stock models, and paired inference |
| `src/equity_signal/` | Shared point-in-time aggregation and market utilities |
| `src/data/` | Source-query template and reusable feature transforms |
| `configs/` | Model, feature, split, and experiment settings |
| `scripts/` | Reusable command-line entry points |
| `notebooks/` | Data quality, feature engineering, and temporal feature selection workflows without stored outputs |
| `tests/` | Synthetic contract checks |

## Models and timing

The demand target is next-week SKU units. Lag-one, seasonal-lag, and recent-mean forecasts are references. The main Dynamic-P95 model uses a TabNet sale gate, a LightGBM spike classifier, a Tweedie LightGBM normal-demand expert, and a LightGBM/FT-Transformer spike-demand blend. Positive historical demand sets P95 spike labels with category and company fallbacks. The selected point rule uses a 0.45 sale threshold, normal weights of 1.00/0.00 for LightGBM/Bayesian, and spike weights of 0.45/0.55 for LightGBM/FT-Transformer. P10/P50/P90 scenarios are separate from the point forecast. Validation selects the gate and weights; `configs/models/spike_uplift_hurdle.yaml` initializes that search at the reported selected values.

Demand development uses expanding 2023 folds with a one-week gap, 2024 validation, and a later 2025 diagnostic. A selected fitted demand artifact is frozen for 2026 inference. The paper's combined 2026 cohort retains the archived first 26 weeks of SKU forecasts exactly and appends only the 18 later weeks. The archive and licensed feature tables must be supplied by the researcher. A newly trained artifact follows the same code path but will produce different forecasts.

The company stage sums forecast SKU units after multiplying by origin-time item prices. It compares forecast revenue with a same-assortment lag-one proxy. A separate correction for each forecast uses the median of the last eight eligible log errors, available at least 14 days after their origins, and clips the factor to `[0.65, 1.45]`. The relative deviation is transformed with `asinh` and clipped to `[-5, 5]`. Corrected lag-one and recent company-revenue forecasts are simpler comparators. Company demand alternatives include MinT reconciliation, EWMA, Kalman, Bayesian, TabNet, FT-Transformer, and gated models.

The return stage fits pooled Bayesian ridge models in 2025 and scores matched issuer-week rows in 2026. M1 has prior issuer/market returns and lagged macro variables; M2 adds observed e-commerce quantity and its four-week change; M3 adds corrected P95. Dated-consensus C2/C3 comparisons use their own matched 14- or 28-day as-of population. The code also supports observed revenue controls, a 2025-fitted orthogonal P95 feature, OLS/ARX, partial and separate pooling, a 50/50 pooled/partial blend, Almon price summaries, optional dated KAP growth, and fixed-setting ridge, elastic net, PLS, random forest, and histogram boosting checks. The primary target is issuer adjusted-close return from the first to fifth following sessions minus the matched XU100 return. Return accuracy is distinct from operational demand accuracy or investment alpha.

Paired M3–M2 and C3–C2 absolute-loss differences are evaluated on identical issuer-week keys. Ten thousand circular four-calendar-week bootstrap draws keep same-date issuers together. A four-lag Newey–West test uses equal-weight calendar-week mean differences; `src/replication/inference.py` also provides Benjamini–Hochberg adjustment for a declared family of comparisons. These are retrospective comparisons.

## Setup and private inputs

Use Python 3.11 and install the base requirements. Neural and Bayesian demand families have optional requirements; TabFM/MinT has a separate environment.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-models.txt
```

The demand input is a Parquet table with one `company_name`, `sku`, and `week_start_date` row per origin, nonnegative `target_next_week_qty`, and every model feature in `configs/data_spike_uplift.yaml`. All features must be available at that origin. The stock-origin input has one issuer-week row with `company_name`, `ticker`, `week_start_date`, `safe_date`, the three macro columns in `src/replication/stock_models.py`, and optionally `log_bloomberg_sales_consensus` with `as_of_date`. Macro values must be lagged by two completed calendar months before use. Daily prices need `ticker`, `trade_date`, and positive, corporate-action-adjusted `close_adjusted`, including XU100. The rolling-beta target needs at least 121 prior daily closes per issuer and XU100. Consensus accounting basis, period, and unit require an external match check.

The notebooks run in order: `01_data_quality_analysis.ipynb` checks the private source table, `02_feature_engineering.ipynb` provides exact-calendar lag and rolling transforms, separates targets, and fits training-only imputation, and `03_feature_selection.ipynb` ranks eligible features using training data and temporal validation. The history helper runs on the complete weekly source panel before year splits; absent SKU-weeks stay missing. The notebooks contain no saved cell outputs. Their optional exports write only to ignored local data directories.

### BigQuery source template

`src/data/source_bq.bq` builds the same weekly feature schema for 2020–2026 and for the separate 2012–2018 origin period. It contains no physical table names. Pass fully qualified table paths as BigQuery STRING query parameters: `orders_source`, `stock_source`, `listing_salable_source`, `listing_status_source`, `campaign_observed_source`, `campaign_plan_source`, `calendar_source`, `catalog_source`, `variant_source`, `output_recent`, and `output_historical`. Pass `recent_complete_through` and `historical_complete_through` as DATE parameters. The output paths must differ; the script replaces those two destination tables when run.

The calendar source must cover every day of each source window and provide `report_date`, `is_ramazan`, and `is_kurban`. The campaign plan source needs `product_sku_id`, `campaign_date`, `published_at`, and `campaign_name`; following-week campaign features use only plans published by the forecast cutoff. Observed campaign records describe the completed origin week only. Catalog and variant views must contain classifications known by each SKU's first observed order. Both source windows need at least 52 earlier weeks for long lags and a complete following week for the target. The four-week target is null when its full future window is unavailable. Source views must expose the column names documented in the SQL comments. Keep all query parameters and generated tables outside the repository.

## Run sequence

```bash
# Fit a new demand artifact on supplied features.
.venv/bin/python -m scripts.prepare_demand_splits \
  --input data/engineered_sku_weeks.parquet --config configs/data_spike_uplift.yaml
.venv/bin/python -m src.main \
  --config configs/experiment_spike_uplift.yaml --evaluate-test

# Score later features using the selected frozen artifact.
.venv/bin/python -m scripts.predict_demand \
  --model data/private/final_model.joblib \
  --input data/private/extended_sku_features.parquet \
  --output experiments/new_runs/sample_run/extended_forecasts.parquet

# Reuse archived first-half forecasts and append only later origin weeks.
.venv/bin/python -m scripts.combine_frozen_forecasts \
  --archived data/private/archived_h1_forecasts.parquet \
  --extension experiments/new_runs/sample_run/extended_forecasts.parquet \
  --last-archived-week 2026-06-29 \
  --output experiments/new_runs/sample_run/combined_forecasts.parquet

# Include 2025 SKU forecast history for the company correction.
.venv/bin/python -m scripts.build_company_signals \
  --history data/private/archived_2025_sku_forecasts.parquet \
  --input experiments/new_runs/sample_run/combined_forecasts.parquet \
  --output experiments/new_runs/sample_run/company_signals.parquet

# Build the market target, then fit matched stock models.
.venv/bin/python -m scripts.build_stock_panel \
  --origins data/private/stock_origins_with_lagged_macro.parquet \
  --prices data/private/daily_adjusted_closes.parquet \
  --output experiments/new_runs/sample_run/stock_panel.parquet
.venv/bin/python -m scripts.run_stock_models \
  --panel experiments/new_runs/sample_run/stock_panel.parquet \
  --signals experiments/new_runs/sample_run/company_signals.parquet \
  --targets is_adjusted_close_return rolling_beta_excess_close_return \
  --consensus-ages 14 28 \
  --output experiments/new_runs/sample_run/stock_comparisons
```

Use a distinct directory name in place of `sample_run` for each run. The stock runner writes model metrics, row-level predictions, and paired contrasts; when both targets and both consensus ages are present, it adds the four-comparison BH adjustment. It also accepts a single `--target` and `--consensus-max-age-days`. `scripts/combine_frozen_forecasts.py` accepts alternate archived prediction and baseline column names through its command-line flags. For the paper's exact numerical outputs, use the original fitted demand artifact, archived forecasts, filtered SKU cohort, point-in-time company/market/macro/consensus inputs, and matching source conventions. Those private inputs and all generated outputs are excluded from this repository.
