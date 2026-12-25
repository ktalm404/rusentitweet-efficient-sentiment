"""Join per-tweet predictions, select on validation, and estimate paired test uncertainty."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from run_experiment import LABELS, scores

OUT = Path("results")
METHODS = ("tiny", "transfer", "adapt")


def read_predictions(split):
    combined = None
    for model in METHODS + (("reference",) if split == "test" else ()):
        d = pd.read_csv(OUT / f"{model}_{split}.csv").rename(columns={"prediction": model})
        if combined is None:
            combined = d
        else:
            merged = combined.merge(d, on=["id", "gold"], validate="one_to_one")
            if not len(merged) == len(combined) == len(d):
                raise ValueError("Inconsistent evaluation rows")
            combined = merged
    # Two agreeing votes determine the label. The adapted encoder breaks a three-way tie.
    combined["vote"] = np.where(combined.tiny == combined.transfer, combined.tiny, combined.adapt)
    return combined


def macro(y, pred, idx):
    k = len(LABELS)
    cm = np.bincount(k*y[idx] + pred[idx], minlength=k*k).reshape(k, k)
    return (2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)).mean()


def main():
    validation = read_predictions("validation")
    candidates = (*METHODS, "vote")
    dev = {m: scores(validation.gold, validation[m]) for m in candidates}
    winner = max(candidates, key=lambda m: dev[m]["macro_f1"])
    test = read_predictions("test")
    baseline = pd.read_csv("artifacts/predictions.csv")[["id", "gold", "prediction"]]
    test = test.merge(baseline.rename(columns={"prediction": "lexical"}), on=["id", "gold"],
                      how="left", validate="one_to_one")
    assert len(test) == 2679 and test.notna().all().all()
    measured = {m: scores(test.gold, test[m]) for m in (*candidates, "reference", "lexical")}
    encoded = {k: pd.Categorical(test[k], categories=LABELS).codes.astype(int)
               for k in ("gold", winner, "reference", "lexical")}
    rng = np.random.default_rng(42)
    diffs = {"lexical": [], "reference": []}
    for _ in range(2000):
        idx = rng.integers(len(test), size=len(test))
        held = macro(encoded["gold"], encoded[winner], idx)
        for other, values in diffs.items():
            values.append(held - macro(encoded["gold"], encoded[other], idx))
    result = {"selected_on_validation": winner, "validation": dev, "test": measured,
              "delta_95_percent": {m: np.quantile(v, [.025,.975]).tolist() for m, v in diffs.items()},
              "per_class": classification_report(test.gold, test[winner], labels=LABELS, output_dict=True),
              "baseline_per_class": classification_report(test.gold, test.lexical, labels=LABELS, output_dict=True),
              "confusion": confusion_matrix(test.gold, test[winner], labels=LABELS).tolist(),
              "labels": LABELS}
    (OUT / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    test.to_csv(OUT / "test_predictions.csv", index=False)


if __name__ == "__main__":
    main()
