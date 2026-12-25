"""Run fixed baselines and validation-only macro-F1 calibration on RuSentiTweet."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.calibration import fit_macro_f1_bias, predict_with_bias  # noqa: E402
from src.reporting import save_confusion_matrix, top_error_rows  # noqa: E402
from src.text import normalize_tweet  # noqa: E402


LABELS = ["negative", "neutral", "positive", "speech", "skip"]


def text_column(values: pd.Series) -> list[str]:
    return [normalize_tweet(x) for x in values.tolist()]


def classifier() -> LogisticRegression:
    return LogisticRegression(
        C=3.0, class_weight="balanced", max_iter=700, solver="saga",
        random_state=42, tol=2e-3,
    )


def vectorizers():
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.98, sublinear_tf=True, max_features=80_000)
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=100_000)
    return {
        "word_tfidf": word,
        "char_tfidf": char,
        "hybrid_tfidf": FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.98, sublinear_tf=True, max_features=80_000)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=100_000)),
        ]),
    }


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(args.data_dir / "rusentitweet_train.csv")
    test = pd.read_csv(args.data_dir / "rusentitweet_test.csv")
    if set(train.label.unique()) != set(LABELS) or set(test.label.unique()) != set(LABELS):
        raise ValueError("Unexpected label set; check dataset version")
    train_text, val_text, train_y, val_y = train_test_split(
        text_column(train.text), train.label.to_numpy(), test_size=0.20,
        random_state=args.seed, stratify=train.label,
    )
    test_text, test_y = text_column(test.text), test.label.to_numpy()
    results, fitted = {}, {}
    for name, vectorizer in vectorizers().items():
        model = Pipeline([( "vectorizer", vectorizer), ("classifier", classifier())])
        model.fit(train_text, train_y)
        validation_pred = model.predict(val_text)
        test_pred = model.predict(test_text)
        results[name] = {"validation": scores(val_y, validation_pred), "test": scores(test_y, test_pred)}
        fitted[name] = model
        print(f"{name:13s} validation macro-F1={results[name]['validation']['macro_f1']:.4f}")

    hybrid = fitted["hybrid_tfidf"]
    val_log_proba = hybrid.predict_log_proba(val_text)
    test_log_proba = hybrid.predict_log_proba(test_text)
    class_order = list(hybrid.named_steps["classifier"].classes_)
    val_indices = pd.Categorical(val_y, categories=class_order).codes
    if np.any(val_indices < 0):
        raise AssertionError("A validation label is absent from the classifier classes")
    bias, calibrated_validation = fit_macro_f1_bias(val_log_proba, val_indices)
    calibrated_pred = np.array(class_order)[predict_with_bias(test_log_proba, bias)]
    results["hybrid_tfidf_macro_f1_calibrated"] = {
        "validation": {"macro_f1": round(calibrated_validation, 4)},
        "test": scores(test_y, calibrated_pred),
        "bias": {label: round(float(value), 3) for label, value in zip(class_order, bias)},
    }
    print(f"calibrated   validation macro-F1={calibrated_validation:.4f}")

    payload = {
        "dataset": {"train_rows": int(len(train)), "test_rows": int(len(test)), "labels": LABELS},
        "protocol": {"validation_share": 0.20, "seed": args.seed, "test_tuned": False},
        "results": results,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report = classification_report(test_y, calibrated_pred, labels=LABELS, digits=4, zero_division=0)
    (args.output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    prediction_frame = test[["id", "text", "label"]].rename(columns={"label": "gold"}).copy()
    prediction_frame["prediction"] = calibrated_pred
    prediction_frame["confidence"] = np.exp(test_log_proba + bias).max(axis=1) / np.exp(test_log_proba + bias).sum(axis=1)
    prediction_frame.to_csv(args.output_dir / "predictions.csv", index=False)
    top_error_rows(test[["id", "text"]], test_y, calibrated_pred, prediction_frame.confidence).to_csv(
        args.output_dir / "high_confidence_errors.csv", index=False
    )
    save_confusion_matrix(test_y, calibrated_pred, LABELS, args.output_dir / "confusion_matrix.png", "Calibrated hybrid model")
    save_confusion_matrix(test_y, fitted["hybrid_tfidf"].predict(test_text), LABELS, args.output_dir / "confusion_matrix_uncalibrated.png", "Uncalibrated hybrid model")
    print(json.dumps(payload["results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
