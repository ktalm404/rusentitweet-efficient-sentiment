"""Train a compact transformer or transfer a frozen Russian sentiment encoder."""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import SVC
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiment import LABELS, scores

TINY = ("cointegrated/rubert-tiny2", "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae")
TRANSFER = ("blanchefort/rubert-base-cased-sentiment-rusentiment", "fbdd54d0b1e4867fc5e862cb9a306dde08429966")
MAX_LEN = 96
SEED = 42


def partitions(data_dir):
    train = pd.read_csv(data_dir / "rusentitweet_train.csv")
    fit, dev = train_test_split(train, stratify=train.label, test_size=0.2, random_state=SEED)
    test = pd.read_csv(data_dir / "rusentitweet_test.csv")
    return [part.reset_index(drop=True) for part in (fit, dev, test)]


def batches(tokens, size, rng=None):
    indices = np.arange(len(tokens))
    if rng is not None:
        rng.shuffle(indices)
    # Shuffle within coarse length buckets during training; omit padded positions from pooling.
    lengths = np.array([len(row) for row in tokens])
    key = lengths[indices] if rng is None else lengths[indices] // 12
    ordered = indices[np.argsort(key, kind="stable")]
    groups = [ordered[i:i + size] for i in range(0, len(tokens), size)]
    if rng is not None:
        rng.shuffle(groups)
    return groups


def pack(tokens, indices, device):
    rows = [torch.tensor(tokens[i]) for i in indices]
    ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0).to(device)
    return {"input_ids": ids, "attention_mask": ids.ne(0).long()}


@torch.inference_mode()
def encode(model, tokens, device, frozen=False):
    model.eval()
    values = None
    for idx in batches(tokens, 48):
        batch = pack(tokens, idx, device)
        out = model(**batch)
        if frozen:
            hidden = out.last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            value = torch.cat([hidden[:, 0, :], pooled], dim=1)
        else:
            value = out.logits
        a = value.float().cpu().numpy()
        if values is None:
            values = np.empty((len(tokens), a.shape[1]), dtype=np.float32)
        values[idx] = a
    return values


def train_tiny(source, dev_y, train_y, tokens, device):
    model = AutoModelForSequenceClassification.from_pretrained(**source, num_labels=len(LABELS)).to(device)
    model.bert.embeddings.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
    rng = np.random.default_rng(SEED)
    truth = torch.as_tensor(train_y, device=device)
    history = []
    best_score = -1
    for epoch in range(1, 6):
        model.train()
        for idx in batches(tokens[0], 48, rng):
            opt.zero_grad(set_to_none=True)
            loss = model(**pack(tokens[0], idx, device), labels=truth[idx]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        dev_pred = encode(model, tokens[1], device).argmax(1)
        score = f1_score(dev_y, dev_pred, average="macro")
        history.append({"epoch": epoch, "validation_macro_f1": float(score)})
        print(history[-1], flush=True)
        if score > best_score:
            best = copy.deepcopy(model.state_dict())
            best_epoch, best_score = epoch, score
    model.load_state_dict(best)
    predictions = [encode(model, t, device).argmax(1) for t in tokens[1:]]
    return predictions, {"history": history, "selected_epoch": best_epoch}


def train_transfer(source, dev_y, train_y, tokens, device):
    model = AutoModel.from_pretrained(**source).to(device, dtype=torch.bfloat16)
    features = []
    for split, t in zip(("fit", "validation"), tokens[:2]):
        features.append(encode(model, t, device, frozen=True))
        print(f"Encoded {split}", flush=True)
    history = []
    best_score = -1
    for c in (1, 4, 16):
        svc = make_pipeline(Normalizer(), SVC(C=c, kernel="rbf", class_weight="balanced", cache_size=512))
        svc.fit(features[0], train_y)
        pred = svc.predict(features[1])
        score = f1_score(dev_y, pred, average="macro")
        history.append({"C": c, "validation_macro_f1": float(score)})
        print(history[-1], flush=True)
        if score > best_score:
            best, best_c, best_score, best_pred = svc, c, score, pred
    test_pred = best.predict(encode(model, tokens[2], device, frozen=True))
    return [best_pred, test_pred], {"history": history, "selected_C": best_c}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["tiny", "transfer"])
    parser.add_argument("--local-model", help="Local snapshot of the pinned checkpoint")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name, revision = TINY if args.method == "tiny" else TRANSFER
    source = {"pretrained_model_name_or_path": args.local_model or name, "revision": revision}
    tokenizer = AutoTokenizer.from_pretrained(**source)
    if tokenizer.pad_token_id != 0:
        raise ValueError("Expected padding ID zero for these BERT checkpoints")
    parts = partitions(args.data_dir)
    tokens = [tokenizer(part.text.tolist(), truncation=True, max_length=MAX_LEN)["input_ids"] for part in parts]
    labels = [np.array([LABELS.index(label) for label in part.label]) for part in parts]
    train = train_tiny if args.method == "tiny" else train_transfer
    predictions, details = train(source, labels[1], labels[0], tokens, device)
    args.out.mkdir(exist_ok=True, parents=True)
    result = {"checkpoint": name, "revision": revision, "seed": SEED, "device": device, **details}
    for split, part, pred in zip(("validation", "test"), parts[1:], predictions):
        names = np.array(LABELS)[pred]
        result[split] = scores(part.label, names)
        if split == "test":
            result["per_class"] = classification_report(part.label, names, labels=LABELS, output_dict=True)
            result["confusion"] = confusion_matrix(part.label, names, labels=LABELS).tolist()
        pd.DataFrame({"id": part.id, "gold": part.label, "prediction": names}).to_csv(
            args.out / f"{args.method}_{split}.csv", index=False)
    (args.out / f"{args.method}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["test"], flush=True)


if __name__ == "__main__":
    main()
