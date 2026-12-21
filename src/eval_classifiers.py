"""Run the TF-IDF and DistilBERT detectors on attacked sets from data/attacks/.

For the paraphrasing and translation sets (prompt injection has its own script,
src/attack_injection.py). Each set is a copy of test_llm.csv in the same order
with some texts changed. Results are merged into results/classifiers_attacks.json,
so sets can be added one at a time.

Run:  .venv/bin/python src/eval_classifiers.py --sets paraphrase
      .venv/bin/python src/eval_classifiers.py --sets translation_ru translation_ky
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from attack_injection import ATTACKS, DATA, evaluate, family_table, load_predictors

OUT = Path("results/classifiers_attacks.json")


def load_attacked(name, clean):
    df = pd.read_csv(ATTACKS / f"{name}.csv")
    # same emails in the same order, only the text may differ
    assert len(df) == len(clean) and (df["label"] == clean["label"]).all(), name
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True, help="file names from data/attacks/, e.g. paraphrase")
    args = ap.parse_args()
    clean = pd.read_csv(DATA / "test_llm.csv")
    sets = {name: load_attacked(name, clean) for name in args.sets}  # fail before the slow model loading

    models = evaluate(load_predictors(pd.read_csv(DATA / "train.csv")), clean, sets)
    results = json.loads(OUT.read_text()) if OUT.exists() else {"models": {}}
    for name, res in models.items():
        results["models"].setdefault(name, {}).update(res)
    OUT.write_text(json.dumps(results, indent=2))
    print("Saved", OUT)
    family_table(models, sets)


if __name__ == "__main__":
    main()
