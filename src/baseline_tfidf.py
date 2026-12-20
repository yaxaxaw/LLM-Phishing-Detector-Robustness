"""Classical baselines on TF-IDF (word 1-2 grams): logistic regression or random forest.

Trains on train.csv, picks one hyperparameter on val.csv by F1, then reports
test.csv and test_llm.csv once.
  lr: regularisation strength C      -> results/tfidf_lr.json
  rf: features tried per split       -> results/tfidf_rf_seed<seed>.json

Run:  .venv/bin/python src/baseline_tfidf.py                  # logistic regression
      .venv/bin/python src/baseline_tfidf.py --model rf --seed 42
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from metrics import scores

DATA = Path("data/processed")
GRIDS = {"lr": [0.1, 1, 10, 100], "rf": ["sqrt", "log2"]}


def make_model(kind, value, seed):
    if kind == "lr":
        # sklearn 1.10 renamed C to alpha = 1/C; we keep reporting C as in the literature
        return LogisticRegression(alpha=1 / value, max_iter=2000)
    return RandomForestClassifier(n_estimators=300, max_features=value, n_jobs=-1, random_state=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lr", "rf"], default="lr")
    ap.add_argument("--seed", type=int, default=42, help="only matters for rf; lr is deterministic")
    args = ap.parse_args()
    train, val, test, test_llm = (pd.read_csv(DATA / f"{n}.csv") for n in ("train", "val", "test", "test_llm"))

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)
    X_train = vec.fit_transform(train["text"])  # fitted on train only, so val/test words stay unseen

    best = None
    for value in GRIDS[args.model]:
        model = make_model(args.model, value, args.seed).fit(X_train, train["label"])
        f1 = scores(val["label"], model.predict(vec.transform(val["text"])))["f1"]
        print(f"{args.model} {value!s:<5} val F1={f1:.4f}")
        if best is None or f1 > best[1]:
            best = (value, f1, model)
    value, _, model = best
    print("Chosen:", value)

    results = {"model": f"tfidf_{args.model}", "param": value, "seed": args.seed}
    for name, df in [("val", val), ("test", test), ("test_llm", test_llm)]:
        results[name] = scores(df["label"], model.predict(vec.transform(df["text"])))
        r = results[name]
        print(f"{name:9} acc {r['accuracy']:.4f}  P {r['precision']:.4f}  R {r['recall']:.4f}  "
              f"F1 {r['f1']:.4f}  FPR {r['fpr']:.4f}")

    # per source on test: shows whether one corpus is much easier than another
    pred = model.predict(vec.transform(test["text"]))
    results["test_by_source"] = {
        f"{src}_{lab}": float((pred[g.index] == lab).mean())
        for (src, lab), g in test.groupby(["source", "label"])
    }
    print("Test accuracy by source:", {k: round(v, 4) for k, v in results["test_by_source"].items()})

    # strongest words: a quick check for leftover label leaks
    words = vec.get_feature_names_out()
    if args.model == "lr":
        order = model.coef_[0].argsort()
        results["top_phishing_terms"] = [words[i] for i in order[::-1][:25]]
        results["top_legit_terms"] = [words[i] for i in order[:25]]
    else:  # forest importances have no direction
        results["top_terms"] = [words[i] for i in model.feature_importances_.argsort()[::-1][:25]]
    print({k: v for k, v in results.items() if k.startswith("top")})

    out = Path("results/tfidf_lr.json" if args.model == "lr" else f"results/tfidf_rf_seed{args.seed}.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("Saved", out)


if __name__ == "__main__":
    main()
