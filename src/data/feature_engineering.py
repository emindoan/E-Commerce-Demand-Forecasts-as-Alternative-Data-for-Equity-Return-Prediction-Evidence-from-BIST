import numpy as np
import pandas as pd


def add_forecasting_features(df):
    """
    Adds additional demand forecasting features.

    Required columns
    ----------------
    sku
    week_start_date
    total_quantity
    weighted_weekly_price
    rolling_avg_qty_12w
    avg_stock_quantity
    buycat_name
    brand
    category_week_qty
    brand_week_qty
    week_of_year
    """

    df = df.copy()

    df["week_start_date"] = pd.to_datetime(df["week_start_date"])

    df = df.sort_values(
        ["sku", "week_start_date"]
    ).reset_index(drop=True)

    # ---------------------------------------------------
    # Active selling weeks
    # ---------------------------------------------------

    active = (df["total_quantity"] > 0).astype(int)

    df["active_weeks_last_12w"] = (
        active.groupby(df["sku"])
        .rolling(12, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )

    df["active_weeks_last_26w"] = (
        active.groupby(df["sku"])
        .rolling(26, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )

    df["sales_probability_last_12w"] = (
        df["active_weeks_last_12w"] / 12
    )

    # ---------------------------------------------------
    # Rolling volatility
    # ---------------------------------------------------

    df["rolling_std_qty_12w"] = (
        df.groupby("sku")["total_quantity"]
        .rolling(12, min_periods=2)
        .std()
        .reset_index(level=0, drop=True)
    )

    df["rolling_cv_qty_12w"] = (
        df["rolling_std_qty_12w"] /
        df["rolling_avg_qty_12w"].replace(0, np.nan)
    )

    # ---------------------------------------------------
    # SKU age
    # ---------------------------------------------------

    first_sale = (
        df.loc[df.total_quantity > 0]
        .groupby("sku")["week_start_date"]
        .min()
    )

    df["first_sale_date"] = df["sku"].map(first_sale)

    df["sku_age_weeks"] = (
        (
            df["week_start_date"] -
            df["first_sale_date"]
        ).dt.days // 7
    )

    # ---------------------------------------------------
    # Stock cover
    # ---------------------------------------------------

    df["stock_cover_weeks"] = (
        df["avg_stock_quantity"] /
        df["rolling_avg_qty_12w"].replace(0, np.nan)
    )

    # ---------------------------------------------------
    # Price change frequency (last 8 weeks)
    # ---------------------------------------------------

    price_changed = (
        df.groupby("sku")["weighted_weekly_price"]
        .diff()
        .fillna(0)
        .ne(0)
        .astype(int)
    )

    df["price_change_count_last_8w"] = (
        price_changed.groupby(df["sku"])
        .rolling(8, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )

    # ---------------------------------------------------
    # Price volatility
    # ---------------------------------------------------

    df["rolling_price_std_8w"] = (
        df.groupby("sku")["weighted_weekly_price"]
        .rolling(8, min_periods=2)
        .std()
        .reset_index(level=0, drop=True)
    )

    # ---------------------------------------------------
    # Price percentile inside category
    # ---------------------------------------------------

    df["category_price_rank"] = (
        df.groupby(
            ["buycat_name", "week_start_date"]
        )["weighted_weekly_price"]
        .rank(pct=True)
    )

    # ---------------------------------------------------
    # Price percentile inside brand
    # ---------------------------------------------------

    df["brand_price_rank"] = (
        df.groupby(
            ["brand", "week_start_date"]
        )["weighted_weekly_price"]
        .rank(pct=True)
    )

    # ---------------------------------------------------
    # Category growth
    # ---------------------------------------------------

    cat = (
        df[["buycat_name",
            "week_start_date",
            "category_week_qty"]]
        .drop_duplicates()
        .sort_values(
            ["buycat_name", "week_start_date"]
        )
    )

    cat["category_growth_1w"] = (
        cat.groupby("buycat_name")["category_week_qty"]
        .pct_change(1)
    )

    cat["category_growth_4w"] = (
        cat.groupby("buycat_name")["category_week_qty"]
        .pct_change(4)
    )

    df = df.merge(
        cat[
            [
                "buycat_name",
                "week_start_date",
                "category_growth_1w",
                "category_growth_4w",
            ]
        ],
        on=["buycat_name", "week_start_date"],
        how="left",
    )

    # ---------------------------------------------------
    # Brand growth
    # ---------------------------------------------------

    brand = (
        df[
            [
                "brand",
                "week_start_date",
                "brand_week_qty",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            ["brand", "week_start_date"]
        )
    )

    brand["brand_growth_1w"] = (
        brand.groupby("brand")["brand_week_qty"]
        .pct_change(1)
    )

    df = df.merge(
        brand[
            [
                "brand",
                "week_start_date",
                "brand_growth_1w",
            ]
        ],
        on=["brand", "week_start_date"],
        how="left",
    )

    # ---------------------------------------------------
    # Cyclic seasonality
    # ---------------------------------------------------

    df["week_sin"] = np.sin(
        2 * np.pi * df["week_of_year"] / 52
    )

    df["week_cos"] = np.cos(
        2 * np.pi * df["week_of_year"] / 52
    )

    df.drop(columns=["first_sale_date"], inplace=True)

    return df


def main() -> None:
    """Enrich a supplied weekly SKU table without embedding source paths."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    frame = add_forecasting_features(pd.read_parquet(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
