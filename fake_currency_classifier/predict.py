from __future__ import annotations

import argparse
import os
import pandas as pd
import numpy as np

from .utils import load_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict fake/original labels from features using a saved model")
    parser.add_argument("--model", required=True, help="Path to saved model joblib")
    parser.add_argument("--input-csv", required=True, help="CSV file with features (optionally includes label column)")
    parser.add_argument("--label-col", default=None, help="If present in input, will be dropped before prediction")
    parser.add_argument("--output-csv", default=None, help="Optional path to save predictions CSV")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    pipeline = load_pipeline(args.model)

    df = pd.read_csv(args.input_csv)
    if args.label_col and args.label_col in df.columns:
        df = df.drop(columns=[args.label_col])

    # Keep numeric columns only; pipeline ColumnSelector will ensure order and missing
    X = df.select_dtypes(include=[np.number])

    preds = pipeline.predict(X)
    output = df.copy()
    output["prediction"] = preds
    proba = None
    if hasattr(pipeline, "predict_proba"):
        try:
            proba = pipeline.predict_proba(X)[:, 1]
            output["proba_fake"] = proba
        except Exception:
            pass

    if args.output_csv:
        os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
        output.to_csv(args.output_csv, index=False)
        print("Saved predictions to:", args.output_csv)
    else:
        # Show a small sample on stdout
        print(output.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
