"""Small contract checks for the paper-specific replication path."""

import unittest

import numpy as np
import pandas as pd

from src.replication.frozen_cohort import combine_frozen_forecasts
from src.replication.inference import benjamini_hochberg, block_interval, paired_comparison
from src.replication.market_panel import build_close_return_panel


class PaperReplicationContracts(unittest.TestCase):
    def test_archive_values_are_preserved_and_overlap_is_discarded(self):
        base = {
            "company_name": "issuer", "sku": "item", "lag_qty_1w": 1.0,
            "weighted_weekly_price": 2.0, "total_revenue": 2.0,
            "total_quantity": 1.0,
        }
        archived = pd.DataFrame([{**base, "week_start_date": "2026-06-29", "prediction": 7.0}])
        extension = pd.DataFrame([
            {**base, "week_start_date": "2026-06-29", "prediction": 999.0},
            {**base, "week_start_date": "2026-07-06", "prediction": 8.0},
        ])
        combined = combine_frozen_forecasts(
            archived, extension, last_archived_week="2026-06-29",
            expected_archived_weeks=1, expected_extension_weeks=1,
        )
        self.assertEqual(combined.prediction.tolist(), [7.0, 8.0])
        self.assertEqual(combined.forecast_source.tolist(), ["archived", "extension"])

    def test_close_target_uses_first_and_fifth_later_closes(self):
        dates = pd.bdate_range("2025-01-01", periods=140)
        prices = pd.concat([
            pd.DataFrame({"ticker": ticker, "trade_date": dates,
                          "close_adjusted": 100.0 + multiplier * np.arange(len(dates))})
            for ticker, multiplier in (("ISS", 2.0), ("XU100", 1.0))
        ], ignore_index=True)
        safe = dates[124]
        origins = pd.DataFrame([{
            "company_name": "issuer", "ticker": "ISS",
            "week_start_date": safe - pd.Timedelta(days=4), "safe_date": safe,
        }])
        panel = build_close_return_panel(origins, prices)
        self.assertEqual(panel.trade_entry_date.iloc[0], dates[125])
        self.assertEqual(panel.trade_exit_date.iloc[0], dates[129])
        expected = (100 + 2 * 129) / (100 + 2 * 125) - (100 + 129) / (100 + 125)
        self.assertAlmostEqual(panel.is_adjusted_close_return.iloc[0], expected)
        self.assertTrue(np.isfinite(panel.rolling_beta_prior_120.iloc[0]))
        self.assertTrue(np.isfinite(panel[["almon_0", "almon_1", "almon_2"]].to_numpy()).all())

    def test_paired_interval_keeps_issuer_rows_together(self):
        dates = pd.date_range("2026-01-05", periods=8, freq="7D")
        records = []
        for date in dates:
            for company in ("a", "b"):
                for block, prediction in (("M2", 0.0), ("M3", 0.5)):
                    records.append({
                        "company_name": company, "week_start_date": date,
                        "population": "full", "estimator": "bayesian_ridge",
                        "block": block, "actual": 1.0, "prediction": prediction,
                    })
        predictions = pd.DataFrame(records)
        comparison = paired_comparison(
            predictions, population="full", baseline_block="M2",
            challenger_block="M3", draws=100,
        )
        self.assertEqual(comparison["issuer_weeks"], 16)
        self.assertEqual(comparison["calendar_weeks"], 8)
        self.assertAlmostEqual(comparison["mae_difference"], -0.5)
        self.assertEqual(block_interval(pd.Series(dates), np.zeros(8), draws=100), (0.0, 0.0))
        np.testing.assert_allclose(benjamini_hochberg(np.array([0.04, 0.01, 0.03, 0.2])),
                                   [0.05333333333333334, 0.04, 0.05333333333333334, 0.2])


if __name__ == "__main__":
    unittest.main()
