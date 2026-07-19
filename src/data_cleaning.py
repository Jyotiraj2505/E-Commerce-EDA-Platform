"""
data_cleaning.py
-----------------
Member A — Data Engineering & EDA Lead
 
Loads the raw e-commerce clickstream data and produces a clean,
analysis-ready dataset saved to data/processed/cleaned_events.parquet.
 
Expected raw schema (multi-category store dataset, e.g. Kaggle
"eCommerce behavior data"):
    event_time     - timestamp string, e.g. "2019-10-01 00:00:00 UTC"
    event_type     - one of: view, cart, purchase
    product_id     - int
    category_id    - int
    category_code  - string, may be missing (e.g. "electronics.smartphone")
    brand          - string, may be missing
    price          - float
    user_id        - int
    user_session   - string (session UUID)
 
Usage:
    python src/data_cleaning.py --input data/raw/events.csv \
        --output data/processed/cleaned_events.parquet
"""
 
import argparse
import logging
from pathlib import Path
 
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
 
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
 
REQUIRED_COLUMNS = [
    "event_time",
    "event_type",
    "product_id",
    "category_id",
    "category_code",
    "brand",
    "price",
    "user_id",
    "user_session",
]
 
VALID_EVENT_TYPES = {"view", "cart", "purchase"}
 
 
# Explicit dtypes cut memory use substantially on large multi-month files
# (category dtype avoids repeating the same strings millions of times).
RAW_DTYPES = {
    "event_type": "category",
    "product_id": "Int64",
    "category_id": "Int64",
    "category_code": "category",
    "brand": "category",
    "price": "float64",
    "user_id": "Int64",
    "user_session": "string",
}
 
 
def load_raw_data(input_paths) -> pd.DataFrame:
    """Load one or more raw CSVs fully into memory. Only safe for small/
    synthetic test data — for the real ~14-19GB uncompressed dataset, use
    clean_data_chunked() / main() instead, which never holds the full file
    in memory."""
    if isinstance(input_paths, str):
        input_paths = [input_paths]
 
    frames = []
    for path in input_paths:
        logger.info("Loading raw data from %s", path)
        df = pd.read_csv(path, dtype=RAW_DTYPES, parse_dates=["event_time"])
 
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"{path} is missing required columns: {missing_cols}")
 
        logger.info("Loaded %d raw rows from %s", len(df), path)
        frames.append(df)
 
    if len(frames) == 1:
        combined = frames[0]
    else:
        combined = pd.concat(frames, ignore_index=True)
        del frames
 
    logger.info("Combined total: %d raw rows across %d file(s)", len(combined), len(input_paths))
    return combined
 
 
def clean_chunk(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline on a single chunk already loaded into
    memory. Used by both the in-memory path (small data) and the chunked
    streaming path (large data)."""
    df = fix_data_types(df)
    df = handle_missing_values(df)
    df = remove_invalid_rows(df)
    return df
 
 
def clean_data_chunked(input_paths, output_path: str, chunksize: int = 2_000_000) -> int:
    """Stream through one or more large raw CSVs in fixed-size chunks,
    cleaning each chunk and appending it straight to a parquet file.
    Memory use stays roughly constant (~chunksize rows) no matter how big
    the input files are.
 
    Returns the total number of cleaned rows written.
    """
    if isinstance(input_paths, str):
        input_paths = [input_paths]
 
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
 
    writer = None
    total_rows = 0
 
    try:
        for path in input_paths:
            logger.info("Streaming %s in chunks of %d rows", path, chunksize)
 
            # Validate columns using just the header before committing to the
            # full chunked read.
            header = pd.read_csv(path, nrows=0)
            missing_cols = [c for c in REQUIRED_COLUMNS if c not in header.columns]
            if missing_cols:
                raise ValueError(f"{path} is missing required columns: {missing_cols}")
 
            reader = pd.read_csv(
                path,
                dtype=RAW_DTYPES,
                parse_dates=["event_time"],
                chunksize=chunksize,
            )
 
            for i, chunk in enumerate(reader):
                cleaned = clean_chunk(chunk)
                if cleaned.empty:
                    continue
 
                table = pa.Table.from_pandas(cleaned, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(out_path, table.schema)
                writer.write_table(table)
 
                total_rows += len(cleaned)
                logger.info(
                    "  %s chunk %d: %d rows in, %d rows kept (running total: %d)",
                    Path(path).name, i, len(chunk), len(cleaned), total_rows,
                )
    finally:
        if writer is not None:
            writer.close()
 
    if total_rows == 0:
        logger.warning("No rows survived cleaning — check your raw data and filters")
 
    logger.info("Chunked cleaning complete: %d total rows saved to %s", total_rows, out_path)
    return total_rows
 
 
def fix_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce columns to their correct types."""
    df = df.copy()
 
    df["event_time"] = pd.to_datetime(df["event_time"], errors="coerce", utc=True)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["user_id"] = pd.to_numeric(df["user_id"], errors="coerce")
    df["product_id"] = pd.to_numeric(df["product_id"], errors="coerce")
    df["category_id"] = pd.to_numeric(df["category_id"], errors="coerce")
 
    df["event_type"] = df["event_type"].astype(str).str.strip().str.lower()
    df["category_code"] = df["category_code"].astype(str).str.strip()
    df["brand"] = df["brand"].astype(str).str.strip()
    df["user_session"] = df["user_session"].astype(str).str.strip()
 
    return df
 
 
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing category_code / brand with 'unknown' instead of dropping rows."""
    df = df.copy()
 
    for col in ("category_code", "brand"):
        df[col] = df[col].replace({"nan": "unknown", "": "unknown", "None": "unknown"})
        df[col] = df[col].fillna("unknown")
 
    return df
 
 
def remove_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that can't be trusted: null keys/timestamp, bad price, bad event_type, dupes."""
    df = df.copy()
    start_len = len(df)
 
    df = df.dropna(subset=["user_id", "product_id", "event_time", "user_session"])
    logger.info("Dropped %d rows with null ids/timestamp/session", start_len - len(df))
 
    before = len(df)
    df = df[df["price"] > 0]
    logger.info("Dropped %d rows with non-positive price", before - len(df))
 
    before = len(df)
    df = df[df["event_type"].isin(VALID_EVENT_TYPES)]
    logger.info("Dropped %d rows with invalid event_type", before - len(df))
 
    before = len(df)
    df = df.drop_duplicates()
    logger.info("Dropped %d exact duplicate rows", before - len(df))
 
    df["user_id"] = df["user_id"].astype("int64")
    df["product_id"] = df["product_id"].astype("int64")
    df["category_id"] = df["category_id"].astype("int64")
 
    df = df.sort_values("event_time").reset_index(drop=True)
    return df
 
 
def clean_data(input_path) -> pd.DataFrame:
    """Full in-memory cleaning pipeline: load -> fix types -> fill missing ->
    remove invalid. Only suitable for small/synthetic data that comfortably
    fits in RAM. For the real ~14-19GB uncompressed dataset, use
    clean_data_chunked() instead (this is what main() calls by default)."""
    df = load_raw_data(input_path)
    df = clean_chunk(df)
    logger.info("Cleaning complete: %d rows remain", len(df))
    return df
 
 
def save_cleaned_data(df: pd.DataFrame, output_path: str) -> None:
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logger.info("Saved cleaned data to %s (%d rows, %d cols)", out_path, len(df), df.shape[1])
 
 
def main():
    parser = argparse.ArgumentParser(description="Clean raw e-commerce clickstream data.")
    parser.add_argument(
        "--input",
        nargs="+",
        default=["data/raw/events.csv"],
        help="Path(s) to raw CSV file(s), e.g. --input data/raw/2019-Oct.csv data/raw/2019-Nov.csv",
    )
    parser.add_argument(
        "--output",
        default="data/processed/cleaned_events.parquet",
        help="Path to save cleaned parquet file",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=2_000_000,
        help="Rows per chunk when streaming large files (default: 2,000,000)",
    )
    parser.add_argument(
        "--no-chunked",
        action="store_true",
        help="Load everything into memory at once instead of streaming in chunks "
        "(only use this for small/synthetic test data)",
    )
    args = parser.parse_args()
 
    if args.no_chunked:
        df = clean_data(args.input)
        save_cleaned_data(df, args.output)
    else:
        clean_data_chunked(args.input, args.output, chunksize=args.chunksize)
 
 
if __name__ == "__main__":
    main()
 