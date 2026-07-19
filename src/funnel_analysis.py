"""
funnel_analysis.py
--------------------
Member A — Data Engineering & EDA Lead

Computes the classic view -> cart -> purchase funnel, plus cohort
funnels split by: new vs returning user, product category, and hour
of day.

Note: this is the "classic" straight-line funnel (counts of sessions
that reached each stage, regardless of order). Member B's
transition_graph.py builds the more realistic, order-aware funnel
from actual click paths, for comparison against this one.

Outputs saved to:
    data/processed/funnel_overall.csv
    data/processed/funnel_by_user_type.csv
    data/processed/funnel_by_category.csv
    data/processed/funnel_by_hour.csv

Usage:
    python src/funnel_analysis.py \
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

STAGES = ["view", "cart", "purchase"]


def _funnel_from_sessions(sessions: pd.DataFrame) -> pd.Series:
    """Given a session-level table, count sessions that reached each stage
    (a session reaches 'cart' if carts_per_session > 0, etc.)."""
    counts = {
        "view": (sessions["views_per_session"] > 0).sum(),
        "cart": (sessions["carts_per_session"] > 0).sum(),
        "purchase": (sessions["purchases_per_session"] > 0).sum(),
    }
    return pd.Series(counts)[STAGES]


def _funnel_table(counts: pd.Series) -> pd.DataFrame:
    """Turn a stage->count Series into a funnel table with conversion and
    drop-off rates relative to the previous stage and to the top of funnel."""
    table = counts.rename("sessions").to_frame()
    table["pct_of_total"] = (table["sessions"] / table["sessions"].iloc[0] * 100).round(2)

    prev = table["sessions"].shift(1)
    table["conversion_from_prev_pct"] = (table["sessions"] / prev * 100).round(2)
    table["dropoff_from_prev_pct"] = (100 - table["conversion_from_prev_pct"]).round(2)

    table.loc[table.index[0], "conversion_from_prev_pct"] = 100.0
    table.loc[table.index[0], "dropoff_from_prev_pct"] = 0.0

    return table.reset_index().rename(columns={"index": "stage"})


def compute_overall_funnel(sessions: pd.DataFrame) -> pd.DataFrame:
    """Overall view -> cart -> purchase funnel across all sessions."""
    counts = _funnel_from_sessions(sessions)
    return _funnel_table(counts)


def compute_cohort_funnel(sessions: pd.DataFrame, cohort_col: str) -> pd.DataFrame:
    """Funnel broken out by a cohort column (e.g. user_type, category, hour_of_day)."""
    results = []
    for cohort_value, group in sessions.groupby(cohort_col):
        counts = _funnel_from_sessions(group)
        table = _funnel_table(counts)
        table.insert(0, cohort_col, cohort_value)
        results.append(table)
    return pd.concat(results, ignore_index=True)


def get_session_top_category(events_path: str) -> pd.DataFrame:
    """Assign each session its most-viewed category_code, for the by-category
    funnel. Reads only the 3 columns needed from the events table instead of
    all 14 — at 100M+ rows that's the difference between a few GB and ~10GB+."""
    view_events = pd.read_parquet(
        events_path, columns=["user_session", "event_type", "category_code"]
    )
    view_events = view_events[view_events["event_type"] == "view"]

    top_category = (
        view_events.groupby(["user_session", "category_code"], observed=True)
        .size()
        .reset_index(name="view_count")
        .sort_values("view_count", ascending=False)
        .drop_duplicates(subset="user_session")[["user_session", "category_code"]]
    )
    return top_category


def main():
    parser = argparse.ArgumentParser(description="Compute overall and cohort funnels.")
    parser.add_argument("--events", default="data/processed/events_features.parquet")
    parser.add_argument("--sessions", default="data/processed/session_features.parquet")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()

    sessions = pd.read_parquet(args.sessions)
    logger.info("Loaded %d sessions", len(sessions))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overall = compute_overall_funnel(sessions)
    overall.to_csv(out_dir / "funnel_overall.csv", index=False)
    logger.info("Saved funnel_overall.csv")

    by_user_type = compute_cohort_funnel(sessions, "user_type")
    by_user_type.to_csv(out_dir / "funnel_by_user_type.csv", index=False)
    logger.info("Saved funnel_by_user_type.csv")

    top_category = get_session_top_category(args.events)
    sessions_with_cat = sessions.merge(top_category, on="user_session", how="left")
    sessions_with_cat["category_code"] = sessions_with_cat["category_code"].fillna("unknown")
    by_category = compute_cohort_funnel(sessions_with_cat, "category_code")
    by_category.to_csv(out_dir / "funnel_by_category.csv", index=False)
    logger.info("Saved funnel_by_category.csv")

    by_hour = compute_cohort_funnel(sessions, "hour_of_day")
    by_hour.to_csv(out_dir / "funnel_by_hour.csv", index=False)
    logger.info("Saved funnel_by_hour.csv")


if __name__ == "__main__":
    main()