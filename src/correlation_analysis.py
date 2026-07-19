"""
correlation_analysis.py
--------------------------
Member A — Data Engineering & EDA Lead

Builds a correlation matrix of numeric/encoded session features against
is_purchase_session, plus a dedicated price-vs-conversion-rate breakdown
per category (a specific relationship called out in the project brief,
since it's one of the clearest levers a retailer can act on).

Outputs saved to:
    data/processed/correlation_matrix.csv
    data/processed/price_conversion_by_category.csv

Usage:
    python src/correlation_analysis.py \
        --events data/processed/events_features.parquet \
        --sessions data/processed/session_features.parquet \
        --output-dir data/processed
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

NUMERIC_FEATURES = [
    "session_duration",
    "views_per_session",
    "carts_per_session",
    "unique_categories_viewed",
    "avg_price_viewed",
    "hour_of_day",
    "day_of_week",
]


def encode_categoricals(sessions: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode user_type so it can enter the correlation matrix."""
    df = sessions.copy()
    df = pd.get_dummies(df, columns=["user_type"], prefix="user_type")
    return df


def build_correlation_matrix(sessions: pd.DataFrame) -> pd.DataFrame:
    """Correlation matrix of numeric/encoded features against is_purchase_session."""
    df = encode_categoricals(sessions)

    encoded_user_type_cols = [c for c in df.columns if c.startswith("user_type_")]
    feature_cols = NUMERIC_FEATURES + encoded_user_type_cols + ["is_purchase_session"]
    feature_cols = [c for c in feature_cols if c in df.columns]

    corr = df[feature_cols].corr()
    return corr


def price_conversion_by_category(events_path: str, sessions: pd.DataFrame) -> pd.DataFrame:
    """For each category, bucket price into quantiles and compute the
    conversion rate (share of sessions that purchased) per bucket.
    Reads only the 4 columns needed from the events table instead of all 14 —
    at 100M+ rows that matters a lot."""
    view_events = pd.read_parquet(
        events_path, columns=["user_session", "event_type", "category_code", "price"]
    )
    view_events = view_events[view_events["event_type"] == "view"][
        ["user_session", "category_code", "price"]
    ]

    # One row per (session, category): average viewed price in that category
    session_category_price = (
        view_events.groupby(["user_session", "category_code"], observed=True)["price"]
        .mean()
        .reset_index()
    )
    del view_events

    merged = session_category_price.merge(
        sessions[["user_session", "is_purchase_session"]], on="user_session", how="left"
    )

    results = []
    for category, group in merged.groupby("category_code"):
        if len(group) < 5:
            # Not enough sessions in this category to bucket meaningfully
            continue
        try:
            group = group.copy()
            group["price_bucket"] = pd.qcut(
                group["price"], q=3, labels=["low", "mid", "high"], duplicates="drop"
            )
        except ValueError:
            continue

        bucket_stats = (
            group.groupby("price_bucket", observed=True)
            .agg(
                sessions=("user_session", "nunique"),
                conversion_rate=("is_purchase_session", "mean"),
                avg_price=("price", "mean"),
            )
            .reset_index()
        )
        bucket_stats.insert(0, "category_code", category)
        bucket_stats["conversion_rate"] = (bucket_stats["conversion_rate"] * 100).round(2)
        bucket_stats["avg_price"] = bucket_stats["avg_price"].round(2)
        results.append(bucket_stats)

    if not results:
        return pd.DataFrame(
            columns=["category_code", "price_bucket", "sessions", "conversion_rate", "avg_price"]
        )

    return pd.concat(results, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Build correlation matrix and price/conversion breakdown.")
    parser.add_argument("--events", default="data/processed/events_features.parquet")
    parser.add_argument("--sessions", default="data/processed/session_features.parquet")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()

    sessions = pd.read_parquet(args.sessions)
    logger.info("Loaded %d sessions", len(sessions))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    corr = build_correlation_matrix(sessions)
    corr.to_csv(out_dir / "correlation_matrix.csv")
    logger.info("Saved correlation_matrix.csv")

    price_conv = price_conversion_by_category(args.events, sessions)
    price_conv.to_csv(out_dir / "price_conversion_by_category.csv", index=False)
    logger.info("Saved price_conversion_by_category.csv")


if __name__ == "__main__":
    main()