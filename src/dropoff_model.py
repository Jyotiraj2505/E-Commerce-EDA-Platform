"""
dropoff_model.py
------------------
Owner: Member B (ML & Modeling Lead)

Purpose:
  Predict whether a session will end WITHOUT a purchase (drop-off risk),
  using a hybrid feature set:
    - Member A's aggregated session-level features (session_features.parquet)
    - Member B's sequence-based features derived from the click path
      (session_sequences.parquet, from transition_graph.py)

  Compares a baseline Logistic Regression against two imbalance-handling
  strategies (SMOTE oversampling vs class-weighting), and evaluates with
  Precision / Recall / F1 / PR-AUC (never plain accuracy, since purchases
  are a small minority class).

IMPORTANT - Leakage guard:
  session_features.parquet's `purchases_per_session` / `is_purchase_session`
  columns ARE the prediction target (or derived directly from it) and are
  EXCLUDED from the feature set. Likewise, sequence features are built only
  from the "purchase"-free portion of each session's path (view/cart events),
  so the model can't just detect "path contains a purchase event" - it has
  to learn genuine pre-purchase browsing patterns.

Input:
  data/processed/session_features.parquet  (Member A's output)
  data/processed/session_sequences.parquet (Member B's transition_graph.py output)

Output:
  data/processed/dropoff_risk_scores.csv   (per-session risk score, for
                                             Member C's dashboard + for
                                             explainability.py to consume)
  Console: baseline vs SMOTE vs class-weighted comparison table
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score, recall_score, f1_score, average_precision_score,
    classification_report,
)

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False


TARGET_COL = "is_purchase_session"

# Columns that must never enter the feature set - direct leakage of the target
LEAKAGE_COLS = {"purchases_per_session", "is_purchase_session"}

ID_COLS = {"user_session", "user_id", "session_start", "session_end"}


def build_sequence_features(sequences: pl.DataFrame) -> pl.DataFrame:
    """
    Build browsing-pattern features from each session's path, EXCLUDING
    any information about whether/when a purchase happened. Only view/cart
    events are used, so these features describe pre-purchase behaviour
    without leaking the outcome itself.
    """
    records = []
    for row in sequences.iter_rows(named=True):
        session_id = row["user_session"]
        full_path = row["path"]

        # strip purchase events entirely - this is the leakage guard
        browsing_path = [e for e in full_path if e != "purchase"]

        seq_length = len(browsing_path)
        n_views = browsing_path.count("view")
        n_carts = browsing_path.count("cart")

        n_view_to_cart = 0
        n_cart_to_view = 0
        n_view_to_view = 0
        for a, b in zip(browsing_path[:-1], browsing_path[1:]):
            if a == "view" and b == "cart":
                n_view_to_cart += 1
            elif a == "cart" and b == "view":
                n_cart_to_view += 1
            elif a == "view" and b == "view":
                n_view_to_view += 1

        last_action = browsing_path[-1] if browsing_path else "none"
        cart_to_view_ratio = n_cart_to_view / n_carts if n_carts > 0 else 0.0
        repeat_view_ratio = n_view_to_view / seq_length if seq_length > 0 else 0.0

        records.append({
            "user_session": session_id,
            "seq_length": seq_length,
            "seq_n_views": n_views,
            "seq_n_carts": n_carts,
            "seq_view_to_cart": n_view_to_cart,
            "seq_cart_to_view": n_cart_to_view,
            "seq_cart_to_view_ratio": cart_to_view_ratio,
            "seq_repeat_view_ratio": repeat_view_ratio,
            "seq_last_action": last_action,
        })

    return pl.DataFrame(records)


def load_and_merge(session_features_path: str, session_sequences_path: str) -> pd.DataFrame:
    session_features = pl.read_parquet(session_features_path)
    sequences = pl.read_parquet(session_sequences_path)

    seq_features = build_sequence_features(sequences)

    merged = session_features.join(seq_features, on="user_session", how="inner")

    print(f"Session features: {session_features.height:,} rows")
    print(f"Sequence features: {seq_features.height:,} rows")
    print(f"Merged (inner join): {merged.height:,} rows")

    return merged.to_pandas()


def build_feature_matrix(df: pd.DataFrame):
    feature_cols = [c for c in df.columns if c not in LEAKAGE_COLS | ID_COLS | {TARGET_COL}]
    X = df[feature_cols].copy()
    y = df[TARGET_COL].astype(int)

    categorical_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    return X, y, numeric_cols, categorical_cols


def make_preprocessor(numeric_cols, categorical_cols):
    # median impute numeric NaNs (e.g. avg_price_viewed is null for sessions
    # with zero "view" events - rare, but real, on 23M sessions) before scaling
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    # most-frequent impute categorical NaNs before one-hot encoding
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ])


def evaluate(y_true, y_pred, y_scores, label):
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    pr_auc = average_precision_score(y_true, y_scores)
    print(f"\n--- {label} ---")
    print(f"Precision: {precision:.4f}  Recall: {recall:.4f}  "
          f"F1: {f1:.4f}  PR-AUC: {pr_auc:.4f}")
    return {"model": label, "precision": precision, "recall": recall,
            "f1": f1, "pr_auc": pr_auc}


def run(session_features_path: str, session_sequences_path: str, output_dir: str,
        train_sample_size: int = 2_000_000, score_chunk_size: int = 1_000_000):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_merge(session_features_path, session_sequences_path)

    # downcast to float32 - halves memory footprint of numeric columns,
    # matters a lot once we're at tens of millions of rows
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = df[col].astype("int32")

    X, y, numeric_cols, categorical_cols = build_feature_matrix(df)

    print(f"\nFeature columns ({len(numeric_cols)} numeric, {len(categorical_cols)} categorical):")
    print(f"  numeric: {numeric_cols}")
    print(f"  categorical: {categorical_cols}")
    print(f"\nClass balance: {y.mean():.4f} purchase rate ({y.sum():,} of {len(y):,} sessions)")

    # For training/model comparison, use a stratified SAMPLE rather than the
    # full dataset. On tens of millions of rows this is standard practice -
    # a few million rows is more than enough for Logistic Regression to
    # converge, and it keeps StandardScaler/OneHotEncoder well within RAM.
    # The FULL dataset still gets scored afterward (see below), so no
    # session is left without a risk score.
    if len(X) > train_sample_size:
        print(f"\nSampling {train_sample_size:,} rows (stratified) for training "
              f"out of {len(X):,} total - avoids memory blowup on the full set.")
        X_sample, _, y_sample, _ = train_test_split(
            X, y, train_size=train_sample_size, random_state=42, stratify=y
        )
    else:
        X_sample, y_sample = X, y

    X_train, X_test, y_train, y_test = train_test_split(
        X_sample, y_sample, test_size=0.2, random_state=42, stratify=y_sample
    )

    preprocessor = make_preprocessor(numeric_cols, categorical_cols)
    results = []

    # 1. Baseline: plain Logistic Regression, no imbalance handling
    baseline = Pipeline([
        ("preprocess", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    baseline.fit(X_train, y_train)
    baseline_scores = baseline.predict_proba(X_test)[:, 1]
    baseline_preds = baseline.predict(X_test)
    results.append(evaluate(y_test, baseline_preds, baseline_scores, "Baseline (no imbalance handling)"))

    # 2. Class-weighted Logistic Regression
    weighted = Pipeline([
        ("preprocess", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    weighted.fit(X_train, y_train)
    weighted_scores = weighted.predict_proba(X_test)[:, 1]
    weighted_preds = weighted.predict(X_test)
    results.append(evaluate(y_test, weighted_preds, weighted_scores, "Class-weighted Logistic Regression"))

    # 3. SMOTE + Logistic Regression
    best_model = weighted
    best_scores_full = None
    if HAS_IMBLEARN:
        smote_pipeline = ImbPipeline([
            ("preprocess", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ])
        smote_pipeline.fit(X_train, y_train)
        smote_scores = smote_pipeline.predict_proba(X_test)[:, 1]
        smote_preds = smote_pipeline.predict(X_test)
        results.append(evaluate(y_test, smote_preds, smote_scores, "SMOTE + Logistic Regression"))
    else:
        print("\nimbalanced-learn not installed - skipping SMOTE comparison "
              "(pip install imbalanced-learn)")

    results_df = pd.DataFrame(results)
    print("\n=== Comparison ===")
    print(results_df.to_string(index=False))

    # pick winner by PR-AUC (the right metric for rare-positive-class problems)
    best_row = results_df.loc[results_df["pr_auc"].idxmax()]
    print(f"\nBest model by PR-AUC: {best_row['model']} (PR-AUC={best_row['pr_auc']:.4f})")

    if best_row["model"].startswith("SMOTE") and HAS_IMBLEARN:
        final_model = smote_pipeline
        final_scores_test = smote_scores
    elif best_row["model"].startswith("Class-weighted"):
        final_model = weighted
        final_scores_test = weighted_scores
    else:
        final_model = baseline
        final_scores_test = baseline_scores

    import joblib
    model_path = output_dir / "dropoff_model.joblib"
    joblib.dump(final_model, model_path)
    print(f"Saved trained model to {model_path}")

    # Save a sample of held-out sessions (with their true session IDs and
    # raw feature values) for explainability.py to run SHAP against. SHAP
    # on the full 23M rows isn't necessary or practical - a few thousand
    # representative sessions is enough for per-session "why" explanations.
    shap_sample_size = min(5000, len(X_test))
    shap_sample_idx = X_test.sample(n=shap_sample_size, random_state=42).index
    shap_sample = df.loc[shap_sample_idx, ["user_session"] + numeric_cols + categorical_cols].copy()
    shap_sample.to_parquet(output_dir / "shap_sample.parquet", index=False)
    joblib.dump({"numeric_cols": numeric_cols, "categorical_cols": categorical_cols},
                output_dir / "feature_columns.joblib")
    print(f"Saved {shap_sample_size:,}-session SHAP sample to "
          f"{output_dir / 'shap_sample.parquet'}")

    # Score the FULL dataset in chunks - scoring all 23M rows at once would
    # hit the same memory problem as training did. Chunking keeps peak
    # memory bounded to score_chunk_size rows at a time regardless of how
    # large the full dataset is.
    print(f"\nScoring full dataset ({len(X):,} rows) in chunks of {score_chunk_size:,} ...")
    out_path = output_dir / "dropoff_risk_scores.csv"
    n_chunks = (len(X) + score_chunk_size - 1) // score_chunk_size

    for i, start in enumerate(range(0, len(X), score_chunk_size)):
        end = min(start + score_chunk_size, len(X))
        X_chunk = X.iloc[start:end]
        scores_chunk = final_model.predict_proba(X_chunk)[:, 1]

        chunk_out = pd.DataFrame({
            "user_session": df["user_session"].iloc[start:end].values,
            "dropoff_risk_score": 1 - scores_chunk,
            "purchase_probability": scores_chunk,
            "actual_is_purchase_session": y.iloc[start:end].values,
        })
        chunk_out.to_csv(out_path, mode="w" if i == 0 else "a",
                          header=(i == 0), index=False)
        print(f"  scored chunk {i + 1}/{n_chunks} ({end:,}/{len(X):,} rows)")

    results_df.to_csv(output_dir / "model_comparison.csv", index=False)

    print(f"\nSaved risk scores for {len(X):,} sessions to {out_path}")

    return final_model, results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train drop-off risk prediction model")
    parser.add_argument("--session-features", default="data/processed/session_features.parquet")
    parser.add_argument("--session-sequences", default="data/processed/session_sequences.parquet")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--train-sample-size", type=int, default=2_000_000,
                         help="Max rows to use for training/comparison (full dataset is still scored)")
    parser.add_argument("--score-chunk-size", type=int, default=1_000_000,
                         help="Rows per chunk when scoring the full dataset")
    args = parser.parse_args()
    run(args.session_features, args.session_sequences, args.output_dir,
        args.train_sample_size, args.score_chunk_size)