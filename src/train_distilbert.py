"""Fine-tune DistilBERT (distilbert-base-uncased) as a phishing classifier.

Trains on train.csv, keeps the epoch with the best validation F1, then reports
test.csv and test_llm.csv. Settings follow Tarapiah et al. [3]: 256 tokens,
learning rate 2e-5, 3 epochs.

Run:  .venv/bin/python src/train_distilbert.py --seed 42
      .venv/bin/python src/train_distilbert.py --limit 500 --epochs 1   # quick check
Writes results/distilbert_seed<seed>.json and saves the best model to models/.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from metrics import scores

MODEL = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"  # pinned for reproducibility
DATA = Path("data/processed")
MAX_LEN, BATCH, LR = 256, 16, 2e-5
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(df, tok, shuffle, seed=0):
    idx = np.random.default_rng(seed).permutation(len(df)) if shuffle else np.arange(len(df))
    for i in range(0, len(df), BATCH):
        part = df.iloc[idx[i:i + BATCH]]
        enc = tok(list(part["text"]), truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        yield enc.to(DEVICE), torch.tensor(part["label"].values, device=DEVICE)


@torch.no_grad()
def predict(model, tok, df):
    model.eval()
    preds = [model(**enc).logits.argmax(-1).cpu() for enc, _ in batches(df, tok, shuffle=False)]
    return torch.cat(preds).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--limit", type=int, help="use only this many train/val/test rows (quick check)")
    args = ap.parse_args()
    set_seed(args.seed)

    data = {n: pd.read_csv(DATA / f"{n}.csv") for n in ("train", "val", "test", "test_llm")}
    if args.limit:
        data = {n: d.head(args.limit) for n, d in data.items()}

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, num_labels=2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    print(f"Device {DEVICE}, train {len(data['train'])} emails, {args.epochs} epochs, seed {args.seed}")

    best = {"f1": -1}
    out_dir = Path(f"models/distilbert_seed{args.seed}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for step, (enc, y) in enumerate(batches(data["train"], tok, shuffle=True, seed=args.seed + epoch), 1):
            loss = model(**enc, labels=y).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            total += loss.item()
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step} loss {total / step:.4f} ({time.time() - start:.0f}s)")
        val = scores(data["val"]["label"], predict(model, tok, data["val"]))
        print(f"Epoch {epoch}: train loss {total / step:.4f}, val F1 {val['f1']:.4f}, {time.time() - start:.0f}s")
        if val["f1"] > best["f1"]:
            best = {"f1": val["f1"], "epoch": epoch}
            if not args.limit:
                model.save_pretrained(out_dir)
                tok.save_pretrained(out_dir)

    if not args.limit:  # evaluate the best epoch, not the last one
        model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(DEVICE)
    results = {"model": "distilbert", "seed": args.seed, "best_epoch": best["epoch"],
               "max_len": MAX_LEN, "batch": BATCH, "lr": LR, "limit": args.limit}
    for name in ("val", "test", "test_llm"):
        results[name] = r = scores(data[name]["label"], predict(model, tok, data[name]))
        print(f"{name:9} acc {r['accuracy']:.4f}  P {r['precision']:.4f}  R {r['recall']:.4f}  "
              f"F1 {r['f1']:.4f}  FPR {r['fpr']:.4f}")

    if not args.limit:
        out = Path(f"results/distilbert_seed{args.seed}.json")
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(results, indent=2))
        print("Saved", out)


if __name__ == "__main__":
    main()
