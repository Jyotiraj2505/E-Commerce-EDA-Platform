"""
explainability.py
-------------------
Owner: Member B (ML & Modeling Lead)

Purpose:
  Run SHAP on the trained drop-off model (from dropoff_model.py) to explain,
  in plain language, WHY a given session was flagged as high or low risk of
  dropping off without purchasing (e.g. "long time on site + no cart action
  = high drop-off risk").

Input (all produced by dropoff_model.py):
  data/processed/dropoff_model.joblib     - trained sklearn Pipeline
  data/processed/shap_sample.parquet      - held-out sessions to explain
  data/processed/feature_columns.joblib   - numeric/categorical column lists

Output:
  data/processed/shap_explanations.csv    - per-session SHAP values +
                                             plain-language explanation,
                                             for Member C's dashboard
                                             "drop-off risk" panel
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


def load_artifacts(model_path: str, sample_path: str, columns_path: str):
    model = joblib.load(model_path)
    sample = pd.read_parquet(sample_path)
    columns = joblib.load(columns_path)
    return model, sample, columns


def get_feature_names_out(preprocessor, numeric_cols, categorical_cols) -> list:
    """
    Recover human-readable feature names after the ColumnTransformer's
    numeric (passthrough names) + one-hot encoded categorical columns.
    """
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        # fallback for older sklearn versions without get_feature_names_out
        cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encode"]
        cat_names = list(cat_encoder.get_feature_names_out(categorical_cols))
        return numeric_cols + cat_names


def explain_reason(row: pd.Series, top_n: int = 2) -> str:
    """
    Turn the top contributing SHAP features for one session into a plain
    English sentence, e.g.:
    "long session with many repeat views and no cart action -> high drop-off risk"
    """
    contributions = row.drop(labels=["user_session", "purchase_probability",
                                      "dropoff_risk_score"], errors="ignore")
    top_features = contributions.abs().sort_values(ascending=False).head(top_n).index

    phrases = []
    for feat in top_features:
        value = contributions[feat]
        direction = "increased" if value > 0 else "decreased"
        # value > 0 pushes toward "purchase" class in our model, so for
        # drop-off risk we want to describe it in terms of RISK, which is
        # the inverse direction
        risk_direction = "lowered drop-off risk" if value > 0 else "raised drop-off risk"
        phrases.append(f"{feat.replace('num__', '').replace('cat__', '').replace('_', ' ')} ({risk_direction})")

    return "; ".join(phrases)


def run(model_path: str, sample_path: str, columns_path: str, output_dir: str,
        background_size: int = 100):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading trained model and SHAP sample ...")
    model, sample, columns = load_artifacts(model_path, sample_path, columns_path)
    numeric_cols = columns["numeric_cols"]
    categorical_cols = columns["categorical_cols"]

    preprocessor = model.named_steps["preprocess"]
    classifier = model.named_steps["clf"]

    feature_cols = numeric_cols + categorical_cols
    X_sample = sample[feature_cols]
    session_ids = sample["user_session"].values

    print("Transforming features through the model's preprocessing pipeline ...")
    X_transformed = preprocessor.transform(X_sample)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    feature_names = get_feature_names_out(preprocessor, numeric_cols, categorical_cols)

    # background dataset for SHAP's expected-value baseline - a subsample
    # keeps this fast, doesn't need to be the full sample
    background = shap.sample(X_transformed, min(background_size, len(X_transformed)), random_state=42)

    print("Running SHAP (LinearExplainer, since the model is Logistic Regression) ...")
    explainer = shap.LinearExplainer(classifier, background)
    shap_values = explainer.shap_values(X_transformed)

    shap_df = pd.DataFrame(shap_values, columns=feature_names)
    shap_df.insert(0, "user_session", session_ids)

    purchase_prob = model.predict_proba(X_sample)[:, 1]
    shap_df["purchase_probability"] = purchase_prob
    shap_df["dropoff_risk_score"] = 1 - purchase_prob

    print("Generating plain-language explanations ...")
    shap_df["explanation"] = shap_df.apply(explain_reason, axis=1)

    out_cols = ["user_session", "dropoff_risk_score", "purchase_probability", "explanation"] + feature_names
    shap_df = shap_df[out_cols]

    out_path = output_dir / "shap_explanations.csv"
    shap_df.to_csv(out_path, index=False)
    print(f"\nSaved {len(shap_df):,} SHAP explanations to {out_path}")

    print("\nExample explanations (5 highest-risk sessions):")
    top_risk = shap_df.sort_values("dropoff_risk_score", ascending=False).head(5)
    for _, row in top_risk.iterrows():
        print(f"  session {row['user_session']}: risk={row['dropoff_risk_score']:.3f} "
              f"-> {row['explanation']}")

    return shap_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SHAP explanations for drop-off predictions")
    parser.add_argument("--model", default="data/processed/dropoff_model.joblib")
    parser.add_argument("--sample", default="data/processed/shap_sample.parquet")
    parser.add_argument("--columns", default="data/processed/feature_columns.joblib")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--background-size", type=int, default=100)
    args = parser.parse_args()
    run(args.model, args.sample, args.columns, args.output_dir, args.background_size)