from __future__ import annotations

import argparse
import json
import os
from typing import Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from .augment import augment_dataframe
from .utils import ColumnSelector, Dataset, load_dataset, save_pipeline, set_random_seed


def build_classifier(name: str, random_state: int | None) -> object:
    if name == "logreg":
        return LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            solver="lbfgs",
            random_state=random_state,
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            n_jobs=-1,
            class_weight="balanced",
            random_state=random_state,
        )
    raise ValueError(f"Unknown classifier: {name}")


def train_and_evaluate(
    dataset: Dataset,
    *,
    classifier_name: str,
    test_size: float,
    use_smote: bool,
    n_augments: int,
    jitter_sigma: float,
    jitter_probability: float,
    dropout_probability: float,
    seed: int | None,
) -> Tuple[object, dict]:
    X = dataset.features
    y = dataset.labels

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    if n_augments > 0 or jitter_sigma > 0 or dropout_probability > 0:
        X_train, y_train = augment_dataframe(
            X_train,
            y_train,
            n_augments=n_augments,
            jitter_sigma=jitter_sigma,
            jitter_probability=jitter_probability,
            dropout_probability=dropout_probability,
            random_state=seed,
        )

    classifier = build_classifier(classifier_name, seed)

    # Build pipeline: select expected columns -> impute -> scale -> (optional SMOTE) -> classifier
    steps = [
        ("select", ColumnSelector(dataset.feature_names)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler(with_mean=True)),
    ]

    if use_smote:
        steps.append(("smote", SMOTE(random_state=seed)))

    steps.append(("clf", classifier))

    pipeline = ImbPipeline(steps)

    # Cross-validation on the training split only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)

    # Fit and evaluate on the holdout test set
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    metrics: dict[str, float] = {}
    metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary")
    metrics["precision"] = float(p)
    metrics["recall"] = float(r)
    metrics["f1"] = float(f1)

    # ROC AUC if probabilities available
    if hasattr(pipeline, "predict_proba") and callable(getattr(pipeline, "predict_proba")):
        try:
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))
        except Exception:
            pass

    metrics["cv_f1_mean"] = float(np.mean(cv_scores))
    metrics["cv_f1_std"] = float(np.std(cv_scores))

    return pipeline, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a fake currency detector on extracted features",
    )
    parser.add_argument("--train-csv", required=True, help="Path to training CSV with features and labels")
    parser.add_argument("--label-col", default="label", help="Name of the label column in CSV")
    parser.add_argument(
        "--classifier",
        choices=["rf", "logreg"],
        default="rf",
        help="Classifier to use: rf (RandomForest), logreg (LogisticRegression)",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout fraction for evaluation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # Augmentation
    parser.add_argument("--use-smote", action="store_true", help="Apply SMOTE oversampling in training")
    parser.add_argument("--n-augments", type=int, default=0, help="Number of augmented copies to add")
    parser.add_argument("--jitter-sigma", type=float, default=0.02, help="Stddev of Gaussian jitter for numeric features")
    parser.add_argument("--jitter-prob", type=float, default=0.5, help="Per-cell probability of applying jitter")
    parser.add_argument("--dropout-prob", type=float, default=0.0, help="Per-cell probability of dropping numeric features to zero")

    # Output
    parser.add_argument("--model-out", default="model_artifacts/fake_currency_model.joblib", help="Where to save the trained pipeline")
    parser.add_argument("--metrics-out", default="model_artifacts/metrics.json", help="Where to save evaluation metrics JSON")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_random_seed(args.seed)

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)

    dataset = load_dataset(args.train_csv, args.label_col)

    pipeline, metrics = train_and_evaluate(
        dataset,
        classifier_name=args.classifier,
        test_size=args.test_size,
        use_smote=args.use_smote,
        n_augments=args.n_augments,
        jitter_sigma=args.jitter_sigma,
        jitter_probability=args.jitter_prob,
        dropout_probability=args.dropout_prob,
        seed=args.seed,
    )

    save_pipeline(pipeline, args.model_out)

    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Saved model to:", args.model_out)
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
