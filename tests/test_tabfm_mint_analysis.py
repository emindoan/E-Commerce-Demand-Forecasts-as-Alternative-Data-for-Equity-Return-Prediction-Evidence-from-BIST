import numpy as np
import pandas as pd

from scripts.analyze_tabfm_mint_results import paired_week_block_bootstrap


def test_paired_week_bootstrap_detects_uniformly_better_challenger():
    rows = []
    for week in pd.date_range("2025-01-06", periods=12, freq="W-MON"):
        for company in ("A", "B"):
            rows.append(
                {
                    "week_start_date": week,
                    "company_name": company,
                    "actual": 100.0,
                    "challenger": 95.0,
                    "reference": 80.0,
                }
            )
    result = paired_week_block_bootstrap(
        pd.DataFrame(rows),
        "challenger",
        "reference",
        repetitions=100,
        block_weeks=3,
        seed=4,
    )

    assert np.isclose(result["delta_wmape"], -0.15)
    assert result["ci_upper"] < 0
    assert result["probability_challenger_better"] == 1.0
