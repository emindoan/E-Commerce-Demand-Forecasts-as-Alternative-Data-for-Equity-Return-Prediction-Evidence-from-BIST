from pathlib import Path

import pandas as pd

from src.inference.frozen_oot_runner import TARGET, build_compatible_feature_frame


def test_oot_feature_builder_isolates_target_and_restores_legacy_fields(tmp_path: Path):
    keys = {
        "sku": ["a", "b"],
        "company_name": ["A", "A"],
        "week_start_date": pd.to_datetime(["2026-01-05", "2026-01-05"]),
    }
    processed = pd.DataFrame(
        {
            **keys,
            "active_weeks_last_12w": [6.0, 12.0],
            "buycat_name": ["x", "y"],
            "total_quantity": [2.0, 3.0],
            "total_revenue": [20.0, 45.0],
            TARGET: [4.0, 5.0],
        }
    )
    raw = pd.DataFrame(
        {
            **keys,
            "month_no": [1, 1],
            "quarter_no": [1, 1],
            "is_month_start": [1, 1],
            "is_month_end": [0, 0],
            "next_week_has_avantaj_camp": [0, 0],
            "next_week_has_flash_sale_camp": [0, 1],
            "next_week_has_mega_camp": [0, 0],
            "weighted_weekly_price": [10.0, 15.0],
        }
    )
    processed_path = tmp_path / "processed.parquet"
    raw_path = tmp_path / "raw.parquet"
    processed.to_parquet(processed_path, index=False)
    raw.to_parquet(raw_path, index=False)

    features, outcomes = build_compatible_feature_frame(processed_path, raw_path)

    assert TARGET not in features
    assert outcomes[TARGET].tolist() == [4.0, 5.0]
    assert features["sales_probability_last_12w"].tolist() == [0.5, 1.0]
    assert features["year"].tolist() == [2026, 2026]
    assert features["weighted_weekly_price"].tolist() == [10.0, 15.0]
