"""Adapt the last RuBERT block and a five-way head to the target training split."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import AutoModel, AutoTokenizer

from contextual import LABELS, MAX_LEN, SEED, TRANSFER, batches, pack, partitions, scores


@torch.inference_mode()
def cache_prefix(prefix, tokens, device):
    rows = [None] * len(tokens)
    for idx in batches(tokens, 48):
        batch = pack(tokens, idx, device)
        hidden = prefix(**batch).last_hidden_state.to("cpu", torch.float16)
        for j, i in enumerate(idx):
            rows[i] = hidden[j, :len(tokens[i])].clone()
    return rows


class LastBlockClassifier(torch.nn.Module):
    def __init__(self, block, width):
        super().__init__()
        self.block = block
        self.dropout = torch.nn.Dropout(0.15)
        self.head = torch.nn.Linear(2 * width, len(LABELS))

    def forward(self, rows, indices, device):
        values = [rows[i] for i in indices]
        lengths = torch.tensor([len(v) for v in values], device=device)
        x = torch.nn.utils.rnn.pad_sequence(values, batch_first=True).to(device, torch.float32)
        keep = torch.arange(x.shape[1], device=device)[None, :] < lengths[:, None]
        mask = (~keep)[:, None, None, :].float() * -10000.
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            hidden = self.block(x, attention_mask=mask)[0]
        mean = (hidden * keep.unsqueeze(-1)).sum(1) / lengths[:, None]
        return self.head(self.dropout(torch.cat([hidden[:, 0], mean], dim=1).float()))


@torch.inference_mode()
def predict(model, rows, device):
    model.eval()
    pred = np.empty(len(rows), dtype=int)
    for idx in batches(rows, 48):
        pred[idx] = model(rows, idx, device).argmax(1).cpu().numpy()
    return pred


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local-model")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name, revision = TRANSFER
    tokenizer = AutoTokenizer.from_pretrained(args.local_model or name, revision=revision)
    prefix = AutoModel.from_pretrained(args.local_model or name, revision=revision)
    block = prefix.encoder.layer[-1]
    prefix.encoder.layer = prefix.encoder.layer[:-1]
    prefix.pooler = None
    prefix.eval().requires_grad_(False).to(device, dtype=torch.bfloat16)
    model = LastBlockClassifier(block, prefix.config.hidden_size).to(device)
    parts = partitions(args.data_dir)
    tokens = [tokenizer(part.text.tolist(), truncation=True, max_length=MAX_LEN)["input_ids"] for part in parts]
    fit, dev = [cache_prefix(prefix, t, device) for t in tokens[:2]]
    print("Cached fit and validation", flush=True)
    fit_y = torch.tensor([LABELS.index(v) for v in parts[0].label], device=device)
    opt = torch.optim.AdamW([{"params": model.block.parameters(), "lr": 3e-5},
                             {"params": model.head.parameters(), "lr": 4e-4}], weight_decay=.01)
    rng = np.random.default_rng(SEED)
    best_score, history = -1, []
    for epoch in range(1, 6):
        model.train()
        for idx in batches(fit, 48, rng):
            opt.zero_grad(set_to_none=True)
            logits = model(fit, idx, device)
            loss = torch.nn.functional.cross_entropy(logits, fit_y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        pred = np.array(LABELS)[predict(model, dev, device)]
        score = f1_score(parts[1].label, pred, average="macro")
        history.append({"epoch": epoch, "validation_macro_f1": float(score)})
        print(history[-1], flush=True)
        if score > best_score:
            best, best_epoch, best_score = copy.deepcopy(model.state_dict()), epoch, score
    model.load_state_dict(best)
    del fit
    test = cache_prefix(prefix, tokens[2], device)
    args.out.mkdir(exist_ok=True, parents=True)
    result = {"checkpoint": name, "revision": revision, "seed": SEED, "device": device,
              "selected_epoch": best_epoch, "history": history}
    for part, rows, split in zip(parts[1:], (dev, test), ("validation", "test")):
        names = np.array(LABELS)[predict(model, rows, device)]
        result[split] = scores(part.label, names)
        if split == "test":
            result["per_class"] = classification_report(part.label, names, labels=LABELS, output_dict=True)
            result["confusion"] = confusion_matrix(part.label, names, labels=LABELS).tolist()
        pd.DataFrame({"id": part.id, "gold": part.label, "prediction": names}).to_csv(
            args.out / f"adapt_{split}.csv", index=False)
    (args.out / "adapt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["test"], flush=True)


if __name__ == "__main__":
    main()
