"""Save the per-email labels of every TF-IDF and DistilBERT run on every set.

The LLM answers are already stored per email; this gives the same for the
classifiers, so src/summarize_results.py can resample emails for its intervals
without running a model.

Run:  .venv/bin/python src/save_predictions.py     (a few minutes)
Writes results/classifier_predictions.csv: set, idx, label, one column per run.
"""
import json
from pathlib import Path

import pandas as pd

from attack_injection import DATA, INJECTIONS, POSITIONS, load_predictors
from eval_classifiers import load_attacked
from metrics import scores

OUT = Path("results/classifier_predictions.csv")


def main():
    clean = pd.read_csv(DATA / "test_llm.csv")
    names = [f"injection_{k}_{p}" for k in INJECTIONS for p in POSITIONS]
    names += ["paraphrase", "translation_ru", "translation_ky"]
    sets = {"test": pd.read_csv(DATA / "test.csv"), "clean": clean} | {n: load_attacked(n, clean) for n in names}
    out = {n: pd.DataFrame({"set": n, "idx": df.index, "label": df["label"]}) for n, df in sets.items()}

    stored = {}  # results published by the earlier scripts: the labels saved here must reproduce them
    for f in ("injection", "classifiers_attacks"):
        for model, res in json.loads(Path(f"results/{f}.json").read_text())["models"].items():
            for n, r in res.items():
                stored[model, n if n in sets else f"injection_{n}"] = r
    for model, run in load_predictors(pd.read_csv(DATA / "train.csv")).items():
        stored[model, "test"] = json.loads(Path(f"results/{model}.json").read_text())["test"]
        for n, df in sets.items():
            out[n][model] = run(df)
            new = scores(df["label"], out[n][model])
            assert all(new[k] == stored[model, n][k] for k in ("tp", "fp", "tn", "fn")), (model, n, new)
        print(model, "matches the stored results on", len(sets), "sets", flush=True)
    pd.concat(out.values()).to_csv(OUT, index=False)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
