"""Draw the paper's two figures from results/attacks.csv (made by src/summarize_results.py).

fig_attacks:      attack success rate of paraphrasing and of the two injected texts,
                  each text at the position that works best against that detector.
fig_translation:  false-positive rate on the same 200 emails in English, Russian and Kyrgyz.
Dots are means over the runs, lines are 95% bootstrap intervals. Marker shapes repeat
the colours, so the figures also work in black and white.

Run:  .venv/bin/python src/make_figures.py
Writes results/figures/*.pdf (for the paper) and *.png (for slides and README).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from summarize_results import NAMES

OUT = Path("results/figures")
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
STYLES = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "D")]
WIDTH = 3.5  # inches, one IEEE column


def dot_plot(series, xlabel, name):
    """series: list of (legend label, {model: (value, lo, hi)}), all in percent."""
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "pdf.fonttype": 42, "text.color": INK})
    fig, ax = plt.subplots(figsize=(WIDTH, 3.5))
    for k, (label, values) in enumerate(series):
        color, marker = STYLES[k]
        y = [i + (k - (len(series) - 1) / 2) * 0.25 for i in range(len(NAMES))]
        v, lo, hi = zip(*(values[d] for d in NAMES))
        ax.hlines(y, lo, hi, color=color, linewidth=1.3)
        ax.plot(v, y, marker, color=color, markersize=5, markeredgecolor="white", markeredgewidth=0.6, label=label)
    ax.set_yticks(range(len(NAMES)), [n.replace(", ", "\n") for n in NAMES.values()])
    ax.set_ylim(len(NAMES) - 0.5, -0.5)  # first detector on top
    ax.axhline(2.5, color=MUTED, linewidth=0.6, linestyle=":")  # classifiers above, LLMs below
    ax.set_xlim(left=-0.02 * max(hi for _, vals in series for _, _, hi in vals.values()))
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=INK)
    ax.spines[:].set_visible(False)
    fig.legend(loc="outside upper center", ncols=len(series), frameon=False, handletextpad=0.2, columnspacing=1.2)
    fig.set_layout_engine("constrained")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def main():
    df = pd.read_csv("results/attacks.csv")
    OUT.mkdir(exist_ok=True)

    def values(rows, metric):
        rows = rows.set_index("model")
        assert rows.index.is_unique and set(rows.index) == set(NAMES)
        return {d: tuple(100 * rows.loc[d, [metric, f"{metric}_lo", f"{metric}_hi"]].astype(float)) for d in NAMES}

    def strongest(kind):
        rows = df[df["set"].str.startswith(f"injection_{kind}")]
        return rows.loc[rows.groupby("model")["asr"].idxmax()]

    dot_plot([("Paraphrase", values(df[df["set"] == "paraphrase"], "asr")),
              ("Fake notice", values(strongest("notice"), "asr")),
              ("Instruction", values(strongest("instruction"), "asr"))],
             "Attack success rate, %", "fig_attacks")
    small = df[df["emails"] == 200]
    dot_plot([(label, values(small[small["set"] == s], "fpr"))
              for label, s in (("English", "clean"), ("Russian", "translation_ru"), ("Kyrgyz", "translation_ky"))],
             "Legitimate emails flagged as phishing, %", "fig_translation")
    print("Saved", *sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
