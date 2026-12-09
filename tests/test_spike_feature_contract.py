from collections import Counter

from src.utils.config import ConfigLoader

STAGE_FEATURE_KEYS = (
    "occurrence_features",
    "spike_features",
    "normal_tree_features",
    "spike_tree_features",
    "ft_features",
)


def test_spike_feature_contract_is_exact_and_leakage_safe():
    model = ConfigLoader.load("configs/models/spike_uplift_hurdle.yaml")
    data = ConfigLoader.load("configs/data_spike_uplift.yaml")
    required = []
    for key in STAGE_FEATURE_KEYS:
        features = model[key]
        assert not [name for name, count in Counter(features).items() if count > 1]
        required.extend(features)
    required.extend(model["normal_regressors"]["bhm"]["fixed_effects"])
    required.extend(["sku", "week_start_date", "company_name", "buycat_name"])

    assert set(data["feature_include"]) == set(required)
    forbidden = {
        "target_next_week_qty",
        "max_stock_quantity",
        "avg_stock_quantity",
        "min_stock_quantity",
        "stock_days_available",
        "stockout_ratio",
        "weekly_stock_flag",
        "stock_cover_weeks",
        "next_week_has_flash_sale_camp",
        "next_week_has_mega_camp",
        "next_week_has_avantaj_camp",
    }
    assert not (set(data["feature_include"]) & forbidden)


def test_sku_is_reserved_for_hierarchical_quantity_models():
    model = ConfigLoader.load("configs/models/spike_uplift_hurdle.yaml")

    assert "sku" not in model["occurrence_features"]
    assert "sku" not in model["spike_features"]
    assert "sku" in model["ft_features"]
    assert model["normal_regressors"]["bhm"]["sku_column"] == "sku"
