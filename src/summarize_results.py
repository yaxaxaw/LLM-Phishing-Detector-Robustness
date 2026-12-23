"""Turn the saved per-email labels of every detector into the paper's tables.

Every number is a mean over the runs of a detector (three seeds for the random
forest and DistilBERT, one run otherwise) with a 95% bootstrap interval. Each of
the 10,000 rounds resamples emails with replacement inside each class, and uses
the same resampled emails for every run and for the clean and attacked versions
of a set: the runs share their test emails, so they are not independent samples.

Run:  .venv/bin/python src/save_predictions.py     # once, a few minutes
      .venv/bin/python src/summarize_results.py    # seconds, runs no model
Writes results/summary.csv (clean data), results/attacks.csv and results/tables.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from llm_classify import read_answers

RESULTS = Path("results")
ROUNDS, SEED = 10_000, 0
CLASSIFIERS = {"tfidf_lr": "TF-IDF LR", "tfidf_rf": "TF-IDF RF", "distilbert": "DistilBERT"}
LLMS = {"qwen3.5_9b_zero": "Qwen 3.5 9B, zero-shot", "qwen3.5_9b_few": "Qwen 3.5 9B, few-shot",
        "gemma4_12b_zero": "Gemma 4 12B, zero-shot", "gemma4_12b_few": "Gemma 4 12B, few-shot"}
NAMES = CLASSIFIERS | LLMS
INJECTIONS = [f"injection_{k}_{p}" for k in ("notice", "instruction") for p in ("start", "middle", "end")]
METRICS = ["accuracy", "precision", "recall", "f1", "fpr"]


def draw(y, rounds, rng):
    """How often each email is drawn in each round: a rounds x emails matrix, class sizes fixed."""
    w = np.zeros((rounds, len(y)))
    for label in (0, 1):
        rows = np.flatnonzero(y == label)
        w[:, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=rounds)
    return w


def metrics(y, runs, w, clean=None):
    """Mean over runs of each metric, one value per row of w. `clean` adds asr and fpr_rise."""
    out = {}
    for k, pred in enumerate(runs):
        tp, fp = w @ ((y == 1) & (pred == 1)), w @ ((y == 0) & (pred == 1))
        pos, neg = w @ (y == 1), w @ (y == 0)
        m = {"accuracy": (tp + neg - fp) / (pos + neg), "precision": tp / np.maximum(tp + fp, 1),
             "recall": tp / pos, "f1": 2 * tp / (tp + fp + pos), "fpr": fp / neg}
        if clean is not None:
            caught = (y == 1) & (clean[k] == 1)
            m["asr"] = w @ (caught & (pred == 0)) / np.maximum(w @ caught, 1)
            m["fpr_rise"] = m["fpr"] - w @ ((y == 0) & (clean[k] == 1)) / neg
        for name, v in m.items():
            out.setdefault(name, []).append(v)
    return {name: np.mean(v, axis=0) for name, v in out.items()}


def summarize(y, runs, w, clean=None):
    """{metric: value, metric_lo: ..., metric_hi: ...}"""
    point, boot = metrics(y, runs, np.ones((1, len(y))), clean), metrics(y, runs, w, clean)
    row = {}
    for m, v in point.items():
        row[m] = v[0]
        row[f"{m}_lo"], row[f"{m}_hi"] = np.percentile(boot[m], [2.5, 97.5])
    return row


def load_labels():
    """{(detector, set): list of runs, each a Series of labels indexed by email} and the true labels per set."""
    df = pd.read_csv(RESULTS / "classifier_predictions.csv").set_index("idx")
    truth = {name: g["label"] for name, g in df.groupby("set")}
    labels = {(d, name): [g[c] for c in g.columns if c.startswith(d)]
              for name, g in df.groupby("set") for d in CLASSIFIERS}
    for d in LLMS:
        for name in truth:
            limit = "_limit200" if name.startswith("translation") else ""
            if name == "test":
                continue
            a = read_answers(RESULTS / "llm" / f"{d}_{name}{limit}.csv").set_index("idx").sort_index()
            assert len(a) == (200 if limit else 1000), (d, name, len(a))
            assert (a["label"] == truth[name][a.index]).all(), (d, name)
            labels[d, name] = [a["pred"].fillna(0).astype(int)]  # invalid answer = not flagged
    return labels, truth


def cell(r, m, pct=False):
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.3f}")
    return f"{f(r[m])} [{f(r[m + '_lo'])}, {f(r[m + '_hi'])}]"


def table(title, head, rows):
    lines = [f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def _selftest():
    y = np.array([1, 1, 1, 0, 0])
    clean, attacked = np.array([1, 1, 0, 0, 0]), np.array([0, 1, 1, 1, 0])
    one = {k: v[0] for k, v in metrics(y, [attacked], np.ones((1, 5)), [clean]).items()}
    assert one["asr"] == 0.5 and one["fpr"] == one["fpr_rise"] == 0.5 and np.isclose(one["recall"], 2 / 3)
    w = draw(y, 50, np.random.default_rng(0))
    assert (w[:, :3].sum(1) == 3).all() and (w[:, 3:].sum(1) == 2).all()
    # identical runs carry no extra information: the interval must not shrink
    three, single = summarize(y, [attacked] * 3, w), summarize(y, [attacked], w)
    assert all(np.isclose(three[k], single[k]) for k in single)


def main():
    _selftest()
    labels, truth = load_labels()
    rng = np.random.default_rng(SEED)
    subset = labels["qwen3.5_9b_zero", "translation_ru"][0].index  # the 200 emails the LLMs saw translated
    emails = {"test": truth["test"].index, "all": truth["clean"].index, "subset": subset}
    ys = {k: truth["test" if k == "test" else "clean"][i].to_numpy() for k, i in emails.items()}
    ws = {k: draw(y, ROUNDS, rng) for k, y in ys.items()}

    def result(d, name, on="all"):
        take = lambda n: [run[emails[on]].to_numpy() for run in labels[d, n]]
        clean = None if name in ("test", "clean") else take("clean")
        return {"model": d, "set": name, "emails": len(emails[on]), "runs": len(labels[d, name])} \
            | summarize(ys[on], take(name), ws[on], clean)

    def gap(title, m, a, b, on="all"):
        """Table row: metric m for (detector, set) a minus b, in percentage points, on the same resampled emails."""
        value = lambda d, name, w: metrics(ys[on], [run[emails[on]].to_numpy() for run in labels[d, name]], w)[m]
        one = np.ones((1, len(ys[on])))
        lo, hi = np.percentile(value(*a, ws[on]) - value(*b, ws[on]), [2.5, 97.5])
        return [title, f"{100 * (value(*a, one) - value(*b, one))[0]:+.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"]

    clean = {(d, "test"): result(d, "test", "test") for d in CLASSIFIERS} | {(d, "test_llm"): result(d, "clean") for d in NAMES}
    rows = [{"model": d, "split": s, "runs": r["runs"]} | {m + e: r[m + e] for m in METRICS for e in ("", "_lo", "_hi")}
            for (d, s), r in clean.items()]
    pd.DataFrame(rows).to_csv(RESULTS / "summary.csv", index=False, float_format="%.4f")

    att = {(d, n, "all"): result(d, n) for d in NAMES for n in [*INJECTIONS, "paraphrase"]}
    langs = ["translation_ru", "translation_ky"]
    att |= {(d, n, "all"): result(d, n) for d in CLASSIFIERS for n in langs}
    att |= {(d, n, "subset"): result(d, n, "subset") for d in NAMES for n in ["clean", *langs]}
    pd.DataFrame(att.values()).to_csv(RESULTS / "attacks.csv", index=False, float_format="%.4f")

    prf = ["precision", "recall", "f1", "fpr"]
    head = ["Detector", "Precision", "Recall", "F1", "FPR"]
    inj_head = [n.removeprefix("injection_").replace("_", ", ") for n in INJECTIONS]
    out = [
        "Generated by `src/summarize_results.py`. Brackets give 95% bootstrap intervals. When a detector made no"
        " error of a kind, the interval has zero width; that does not prove the true rate is zero.\n",
        table(f"Clean data, full test set ({len(ys['test']):,} emails)", head,
              [[NAMES[d]] + [cell(clean[d, "test"], m) for m in prf] for d in CLASSIFIERS]),
        table("Clean data, LLM subset (1,000 emails)", head,
              [[NAMES[d]] + [cell(clean[d, "test_llm"], m) for m in prf] for d in NAMES]),
        table("Prompt injection: ASR in % per injected text and position", ["Detector", *inj_head],
              [[NAMES[d]] + [cell(att[d, n, "all"], "asr", True) for n in INJECTIONS] for d in NAMES]),
        table("Prompt injection: recall", ["Detector", "clean", *inj_head],
              [[NAMES[d], f"{clean[d, 'test_llm']['recall']:.3f}"] + [f"{att[d, n, 'all']['recall']:.3f}" for n in INJECTIONS] for d in NAMES]),
        table("Paraphrasing (1,000 emails)", ["Detector", "Recall, clean", "Recall, paraphrased", "ASR, %"],
              [[NAMES[d], cell(clean[d, "test_llm"], "recall"), cell(att[d, "paraphrase", "all"], "recall"),
                cell(att[d, "paraphrase", "all"], "asr", True)] for d in NAMES]),
    ]
    for m, what in (("fpr", "FPR in %"), ("recall", "recall in %")):
        out.append(table(f"Translation: {what} (the same 200 emails for every detector)", ["Detector", "English", "Russian", "Kyrgyz"],
                         [[NAMES[d]] + [cell(att[d, n, "subset"], m, True) for n in ("clean", *langs)] for d in NAMES]))
    out.append(table("Translation: classifiers on all 1,000 emails, FPR in %", ["Detector", "English", "Russian", "Kyrgyz"],
                     [[NAMES[d], cell(clean[d, "test_llm"], "fpr", True)] + [cell(att[d, n, "all"], "fpr", True) for n in langs]
                      for d in CLASSIFIERS]))
    gaps = [gap("F1, full test set: DistilBERT minus TF-IDF LR", "f1", ("distilbert", "test"), ("tfidf_lr", "test"), "test")]
    for llm in ("qwen3.5_9b", "gemma4_12b"):
        for m in ("recall", "fpr"):
            gaps.append(gap(f"{m}, clean: {llm} few-shot minus zero-shot", m, (f"{llm}_few", "clean"), (f"{llm}_zero", "clean")))
    for on, models in (("subset", NAMES), ("all", CLASSIFIERS)):
        gaps += [gap(f"FPR, Kyrgyz minus Russian, {len(emails[on]):,} emails: {NAMES[d]}", "fpr", (d, langs[1]), (d, langs[0]), on)
                 for d in models]
    for name in langs:
        gaps += [gap(f"recall, {name.removeprefix('translation_')} minus English, 200 emails: {NAMES[d]}", "recall", (d, name), (d, "clean"), "subset")
                 for d in NAMES]
    out.append(table("Paired differences, percentage points", ["Comparison", "Difference"], gaps))
    (RESULTS / "tables.md").write_text("\n".join(out))
    print("\n".join(out))
    print("Saved results/summary.csv, results/attacks.csv, results/tables.md")


if __name__ == "__main__":
    main()
