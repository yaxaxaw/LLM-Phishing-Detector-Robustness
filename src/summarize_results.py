"""Collect results/*.json into one table: mean over seeds with a 95% bootstrap CI.

The metrics depend only on the four confusion counts (tp, fp, tn, fn), so
resampling test emails with replacement is the same as drawing new counts from
a multinomial. Each bootstrap round redraws the counts of every seed and averages
the metric over seeds; the CI is the 2.5th-97.5th percentile of that average.

Run:  .venv/bin/python src/summarize_results.py
Writes results/summary.csv.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path("results")
SPLITS = ["test", "test_llm"]
METRICS = ["accuracy", "precision", "recall", "f1", "fpr"]
ROUNDS, SEED = 10_000, 0


def metric_arrays(tp, fp, tn, fn):
    """Vectorised version of metrics.scores for arrays of counts."""
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.nan_to_num(tp / (tp + fp))
        r = np.nan_to_num(tp / (tp + fn))
        return {
            "accuracy": (tp + tn) / (tp + fp + tn + fn),
            "precision": p,
            "recall": r,
            "f1": np.nan_to_num(2 * p * r / (p + r)),
            "fpr": np.nan_to_num(fp / (fp + tn)),
        }


def bootstrap(runs, rng):
    """runs: list of result dicts for one model/split. Returns {metric: (mean, lo, hi)}."""
    boot = defaultdict(list)
    for r in runs:
        counts = np.array([r["tp"], r["fp"], r["tn"], r["fn"]])
        draws = rng.multinomial(counts.sum(), counts / counts.sum(), size=ROUNDS)
        for m, v in metric_arrays(*draws.T).items():
            boot[m].append(v)
    out = {}
    for m in METRICS:
        mean_over_seeds = np.mean(boot[m], axis=0)
        out[m] = (np.mean([r[m] for r in runs]), *np.percentile(mean_over_seeds, [2.5, 97.5]))
    return out


def main():
    runs = defaultdict(list)
    for f in sorted(RESULTS.glob("*.json")):
        r = json.loads(f.read_text())
        if "model" in r and all(s in r for s in SPLITS):  # skip attack and LLM files, they have other keys
            runs[r["model"]].append(r)

    rng = np.random.default_rng(SEED)
    rows = []
    for model, rs in runs.items():
        for split in SPLITS:
            row = {"model": model, "split": split, "runs": len(rs)}
            for m, (mean, lo, hi) in bootstrap([r[split] for r in rs], rng).items():
                row[m], row[f"{m}_lo"], row[f"{m}_hi"] = mean, lo, hi
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "summary.csv", index=False, float_format="%.4f")

    for split in SPLITS:
        print(f"\n{split}  (mean over runs, 95% CI)")
        for _, r in df[df.split == split].iterrows():
            cells = "  ".join(f"{m} {r[m]:.4f} [{r[m + '_lo']:.4f}-{r[m + '_hi']:.4f}]" for m in ("recall", "f1", "fpr"))
            print(f"  {r['model']:10} runs={r['runs']}  {cells}")
    print("\nSaved", RESULTS / "summary.csv")


if __name__ == "__main__":
    m = metric_arrays(np.array([1]), np.array([1]), np.array([1]), np.array([1]))
    assert all(float(v[0]) == 0.5 for v in m.values()), m
    main()
