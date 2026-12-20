"""Classical baseline: TF-IDF (word 1-2 grams) + logistic regression.

Trains on train.csv, picks the regularisation strength C on val.csv by F1,
then reports test.csv and test_llm.csv once. Writes results/tfidf_lr.json.

Run:  .venv/bin/python baseline_tfidf.py
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from metrics import scores

DATA = Path("data/processed")
OUT = Path("results/tfidf_lr.json")
C_GRID = [0.1, 1, 10, 100]


def main():
    train, val, test, test_llm = (pd.read_csv(DATA / f"{n}.csv") for n in ("train", "val", "test", "test_llm"))

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)
    X_train = vec.fit_transform(train["text"])  # fitted on train only, so val/test words stay unseen

    best = None
    for c in C_GRID:
        # sklearn 1.10 renamed C to alpha = 1/C; we keep reporting C as in the literature
        model = LogisticRegression(alpha=1 / c, max_iter=2000).fit(X_train, train["label"])
        f1 = scores(val["label"], model.predict(vec.transform(val["text"])))["f1"]
        print(f"C={c:<5} val F1={f1:.4f}")
        if best is None or f1 > best[1]:
            best = (c, f1, model)
    c, _, model = best
    print("Chosen C =", c)

    results = {"model": "tfidf_lr", "C": c}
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

    # strongest words in each direction: a quick check for leftover label leaks
    words = vec.get_feature_names_out()
    order = model.coef_[0].argsort()
    results["top_phishing_terms"] = [words[i] for i in order[::-1][:25]]
    results["top_legit_terms"] = [words[i] for i in order[:25]]
    print("Top phishing terms:", results["top_phishing_terms"])
    print("Top legitimate terms:", results["top_legit_terms"])

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print("Saved", OUT)


if __name__ == "__main__":
    main()
