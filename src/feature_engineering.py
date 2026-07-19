"""
feature_engineering.py
------------------------
Member A — Data Engineering & EDA Lead

Takes the cleaned event-level data and builds:
  1. An enriched event-level table (time features, price bucket, user tag)
  2. A session-level table (one row per user_session) with aggregated
     stats that Member B will extend with sequence-based features.

Processes the input in CHUNKS so memory stays roughly constant even at
100M+ rows — nothing here ever loads the full cleaned dataset into memory
at once. This mirrors the approach in data_cleaning.py.

How it works (3 passes, each one cheap):
  Pass 1 (price column only): compute global price quantile edges, used
          so price_bucket boundaries are consistent across the whole
          dataset, not recomputed differently per chunk.
  Pass 2 (user_id + event_time only): compute each user's global
          first-seen timestamp, used to tag new-vs-returning.
  Pass 3 (full chunked pass): add event-level features and stream them to
          events_features.parquet chunk-by-chunk, while also building small
          partial per-chunk session aggregates. These partials are
          concatenated and combined into the final session_features table
          at the end (they're far smaller than the raw event data, so this
          final combination step is cheap).

Outputs saved to:
    data/processed/events_features.parquet   (event-level)
    data/processed/session_features.parquet  (session-level)

Usage:
    python src/feature_engineering.py \
        --input data/processed/cleaned_events.parquet \
        --events-output data/processed/events_features.parquet \
        --sessions-output data/processed/session_features.parquet
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PRICE_BUCKET_LABELS = ["low", "mid", "high"]


# --------------------------------------------------------------------------
# Pass 1: global price quantile edges (reads only the 'price' column)
# --------------------------------------------------------------------------
def compute_global_price_edges(input_path: str, n_buckets: int = 3) -> np.ndarray:
    logger.info("Pass 1/3: computing global price quantile edges")
    price = pd.read_parquet(input_path, columns=["price"])["price"]
    quantiles = np.linspace(0, 1, n_buckets + 1)
    edges = np.unique(price.quantile(quantiles).values)
    del price
    if len(edges) < 3:
        logger.warning("Price has too few distinct quantile edges; falling back to a single 'mid' bucket")
    logger.info("Price bucket edges: %s", edges)
    return edges


def apply_price_bucket(df: pd.DataFrame, edges: np.ndarray) -> pd.DataFrame:
    if len(edges) < 3:
        df["price_bucket"] = "mid"
        return df
    labels = PRICE_BUCKET_LABELS[: len(edges) - 1]
    df["price_bucket"] = pd.cut(df["price"], bins=edges, labels=labels, include_lowest=True).astype(str)
    return df


# --------------------------------------------------------------------------
# Pass 2: global first-seen timestamp per user (reads only 2 columns, chunked)
# --------------------------------------------------------------------------
def compute_global_first_seen(input_path: str, chunksize: int) -> pd.Series:
    logger.info("Pass 2/3: computing each user's global first-seen timestamp")
    partial_mins = []
    df2 = pd.read_parquet(input_path, columns=["user_id", "event_time"])
    # read_parquet loads the 2 selected columns fully, but that's only ~2 of
    # 9 columns' worth of memory — still chunk the *grouping* to keep peak
    # memory down during the groupby itself on very large row counts.
    n = len(df2)
    for start in range(0, n, chunksize):
        chunk = df2.iloc[start:start + chunksize]
        partial_mins.append(chunk.groupby("user_id", sort=False)["event_time"].min())
    del df2
    first_seen = pd.concat(partial_mins).groupby(level=0).min()
    logger.info("Computed first-seen timestamps for %d unique users", len(first_seen))
    return first_seen


def apply_user_type(df: pd.DataFrame, first_seen: pd.Series) -> pd.DataFrame:
    mapped_first_seen = df["user_id"].map(first_seen)
    df["user_type"] = np.where(df["event_time"] == mapped_first_seen, "new", "returning")
    return df


# --------------------------------------------------------------------------
# Pass 3: main chunked pass — event features + partial session aggregates
# --------------------------------------------------------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["hour_of_day"] = df["event_time"].dt.hour
    df["day_of_week"] = df["event_time"].dt.dayofweek  # 0=Mon ... 6=Sun
    df["is_weekend"] = df["day_of_week"].isin([5, 6])
    return df


def build_event_features_chunk(chunk: pd.DataFrame, price_edges: np.ndarray, first_seen: pd.Series) -> pd.DataFrame:
    chunk = add_time_features(chunk)
    chunk = apply_price_bucket(chunk, price_edges)
    chunk = apply_user_type(chunk, first_seen)
    return chunk


def session_partials_from_chunk(chunk: pd.DataFrame) -> dict:
    """Compute small per-chunk partial aggregates for the session table.
    These get concatenated across chunks and combined once at the end —
    they're far smaller than the raw chunk itself."""
    minmax = chunk.groupby("user_session", sort=False, observed=True)["event_time"].agg(
        session_min="min", session_max="max"
    ).reset_index()

    user_id_partial = chunk.groupby("user_session", sort=False, observed=True)["user_id"].first().reset_index()

    counts_long = (
        chunk.groupby(["user_session", "event_type"], sort=False, observed=True)
        .size()
        .reset_index(name="count")
    )

    view_chunk = chunk.loc[chunk["event_type"] == "view"]
    price_partial = (
        view_chunk.groupby("user_session", sort=False, observed=True)["price"]
        .agg(price_sum="sum", price_count="count")
        .reset_index()
    )

    cat_pairs = chunk[["user_session", "category_id"]].drop_duplicates()

    return {
        "minmax": minmax,
        "user_id": user_id_partial,
        "counts": counts_long,
        "price": price_partial,
        "cat_pairs": cat_pairs,
    }


def combine_session_partials(partials: dict, first_seen: pd.Series) -> pd.DataFrame:
    """Combine all per-chunk partials into the final one-row-per-session table."""
    logger.info("Combining session partials into final session_features table")

    minmax_all = pd.concat(partials["minmax"], ignore_index=True)
    session_time = minmax_all.groupby("user_session", sort=False).agg(
        session_start=("session_min", "min"), session_end=("session_max", "max")
    )

    user_id_all = pd.concat(partials["user_id"], ignore_index=True)
    user_id_final = user_id_all.groupby("user_session", sort=False)["user_id"].first()

    counts_all = pd.concat(partials["counts"], ignore_index=True)
    counts_final = (
        counts_all.groupby(["user_session", "event_type"], sort=False)["count"]
        .sum()
        .unstack(fill_value=0)
    )
    for col in ("view", "cart", "purchase"):
        if col not in counts_final.columns:
            counts_final[col] = 0
    counts_final = counts_final.rename(
        columns={"view": "views_per_session", "cart": "carts_per_session", "purchase": "purchases_per_session"}
    )[["views_per_session", "carts_per_session", "purchases_per_session"]]

    price_all = pd.concat(partials["price"], ignore_index=True)
    price_final = price_all.groupby("user_session", sort=False).agg(
        price_sum=("price_sum", "sum"), price_count=("price_count", "sum")
    )
    price_final["avg_price_viewed"] = price_final["price_sum"] / price_final["price_count"]

    cat_pairs_all = pd.concat(partials["cat_pairs"], ignore_index=True).drop_duplicates()
    unique_categories = cat_pairs_all.groupby("user_session", sort=False)["category_id"].nunique()
    unique_categories.name = "unique_categories_viewed"

    sessions = (
        session_time.join(user_id_final)
        .join(counts_final)
        .join(price_final[["avg_price_viewed"]])
        .join(unique_categories)
        .reset_index()
    )

    sessions["session_duration"] = (sessions["session_end"] - sessions["session_start"]).dt.total_seconds()
    sessions["hour_of_day"] = sessions["session_start"].dt.hour
    sessions["day_of_week"] = sessions["session_start"].dt.dayofweek
    mapped_first_seen = sessions["user_id"].map(first_seen)
    sessions["user_type"] = np.where(sessions["session_start"] == mapped_first_seen, "new", "returning")

    for col in ("views_per_session", "carts_per_session", "purchases_per_session"):
        sessions[col] = sessions[col].fillna(0).astype("int32")
    sessions["is_purchase_session"] = (sessions["purchases_per_session"] > 0).astype("int8")

    return sessions


def save_table(df: pd.DataFrame, output_path: str) -> None:
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logger.info("Saved %s (%d rows, %d cols)", out_path, len(df), df.shape[1])


def run_chunked(input_path: str, events_output: str, sessions_output: str, chunksize: int) -> None:
    price_edges = compute_global_price_edges(input_path)
    first_seen = compute_global_first_seen(input_path, chunksize)

    events_out_path = Path(events_output)
    events_out_path.parent.mkdir(parents=True, exist_ok=True)
    if events_out_path.exists():
        events_out_path.unlink()

    logger.info("Pass 3/3: building event features + session partials, streaming to disk")

    parquet_file = pq.ParquetFile(input_path)
    writer = None
    partials = {"minmax": [], "user_id": [], "counts": [], "price": [], "cat_pairs": []}
    total_rows = 0

    for i, batch in enumerate(parquet_file.iter_batches(batch_size=chunksize)):
        chunk = batch.to_pandas()
        chunk = build_event_features_chunk(chunk, price_edges, first_seen)

        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(events_out_path, table.schema)
        writer.write_table(table)

        chunk_partials = session_partials_from_chunk(chunk)
        for key, val in chunk_partials.items():
            partials[key].append(val)

        total_rows += len(chunk)
        logger.info("  chunk %d: %d rows processed (running total: %d)", i, len(chunk), total_rows)

    if writer is not None:
        writer.close()
    logger.info("Saved %s (%d rows)", events_out_path, total_rows)

    sessions = combine_session_partials(partials, first_seen)
    save_table(sessions, sessions_output)


def main():
    parser = argparse.ArgumentParser(description="Build event- and session-level features.")
    parser.add_argument("--input", default="data/processed/cleaned_events.parquet")
    parser.add_argument("--events-output", default="data/processed/events_features.parquet")
    parser.add_argument("--sessions-output", default="data/processed/session_features.parquet")
    parser.add_argument(
        "--chunksize",
        type=int,
        default=2_000_000,
        help="Rows per chunk when streaming through the cleaned data (default: 2,000,000)",
    )
    args = parser.parse_args()

    run_chunked(args.input, args.events_output, args.sessions_output, args.chunksize)


if __name__ == "__main__":
    main()