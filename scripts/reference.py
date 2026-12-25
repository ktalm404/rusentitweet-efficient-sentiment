"""Evaluate the authors' fixed checkpoint on the official test (no fitting)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from contextual import LABELS, encode, scores

NAME = "sismetanin/rubert-rusentitweet"
REV = "3d0096723baa6adbe1052ce4277bcc6982dfdddd"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local-model")
    p.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = args.local_model or NAME
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REV)
    model = AutoModelForSequenceClassification.from_pretrained(source, revision=REV).to(device)
    test = pd.read_csv(args.data_dir / "rusentitweet_test.csv")
    tokens = tokenizer(test.text.tolist(), truncation=True, max_length=128)["input_ids"]
    # Author notebook uses sklearn LabelEncoder; skip precedes speech alphabetically.
    names = np.array(sorted(LABELS))[encode(model, tokens, device).argmax(1)]
    result = {"name": NAME, "revision": REV, "test": scores(test.label, names),
              "per_class": classification_report(test.label, names, output_dict=True)}
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "reference.json").write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame({"id": test.id, "gold": test.label, "prediction": names}).to_csv(
        args.out / "reference_test.csv", index=False)
    print(result["test"])


if __name__ == "__main__":
    main()
