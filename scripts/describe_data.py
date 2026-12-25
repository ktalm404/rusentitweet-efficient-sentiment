"""Describe the unmodified CSV texts under the experiment's fixed split."""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    train = pd.read_csv("data/raw/rusentitweet_train.csv")
    test = pd.read_csv("data/raw/rusentitweet_test.csv")
    fit, dev = train_test_split(train, stratify=train.label, test_size=0.2, random_state=42)
    examples = {
        "negative": "Удаляю твитор если продолжу психовать",
        "neutral": "вспомнила что завтра курьер",
        "positive": "Люблю их обоих",
        "speech": "всем привет",
        "skip": "ВАРАЭ ВАРАЭЭ",
    }
    for label, text in examples.items():
        assert ((fit.label == label) & (fit.text == text)).any()
    result = {"examples_fit": examples, "splits": {},
              "text_overlap_fit_test": len(set(fit.text) & set(test.text)),
              "id_overlap_train_test": len(set(train.id) & set(test.id))}
    for split, frame in (("fit", fit), ("validation", dev), ("test", test)):
        counts = {}
        for unit, lengths in (("whitespace_tokens", frame.text.str.split().str.len()),
                              ("characters", frame.text.str.len())):
            counts[unit] = {k: round(float(v), 2) for k, v in
                            {"mean": lengths.mean(), "median": lengths.median(),
                             "p95": lengths.quantile(.95), "min": lengths.min(),
                             "max": lengths.max()}.items()}
        result["splits"][split] = {"rows": len(frame), "labels": frame.label.value_counts().to_dict(),
                                   "length": counts}
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "dataset.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
