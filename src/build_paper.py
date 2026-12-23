"""Turn notes/D5_Paper_source.md into an IEEE two-column LaTeX paper for Overleaf.

Handles exactly the Markdown the source uses: headings, bold/italic/code, lists,
"**Table N.** caption" followed by a table, and "**Fig. N.** caption <!-- file -->".
Table, figure and citation numbers come from LaTeX. Edit the source, not main.tex.

Run:  .venv/bin/python src/build_paper.py
Writes paper/main.tex and paper/overleaf.zip (upload: New Project > Upload Project).
"""
import re
import zipfile
from pathlib import Path

from build_d3 import KEY, REFS

SRC = Path("notes/D5_Paper_source.md")
OUT = Path("paper")
FIGURES = Path("results/figures")
KEYWORDS = "phishing detection, large language models, prompt injection, paraphrasing, machine translation, robustness"
WIDE = 6  # tables with this many columns, or with intervals in several columns, span both text columns

HEAD = r"""\documentclass[conference]{IEEEtran}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb,graphicx,booktabs,tabularx,url,cite}
\urlstyle{same}
\newcolumntype{C}{>{\centering\arraybackslash}X}
\begin{document}
\title{%s}
\author{\IEEEauthorblockN{Azimbai Zhoodarov and Emirkhan Kaldarbekov}
\IEEEauthorblockA{Group COMCEH-24, Information Security\\
Ala-Too International University\\
Bishkek, Kyrgyzstan}}
\maketitle
"""
ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
          "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}",
          "∈": r"$\in$", "✓": r"$\checkmark$"}


def escape(s):
    return "".join(ESCAPE.get(c, c) for c in s)


def inline(s):
    """One paragraph or table cell of Markdown -> LaTeX."""
    kept = []

    def keep(latex):  # park finished LaTeX so that later rules do not touch it
        kept.append(latex)
        return f"\x00{len(kept) - 1}\x00"

    s = re.sub(r"`([^`]+)`", lambda m: keep(r"\texttt{" + escape(m[1]).replace("-", r"-\allowbreak ") + "}"), s)
    s = KEY.sub(lambda m: keep(rf"\cite{{{m[1]}}}"), s)
    s = re.sub(r"\bTable (\d)", lambda m: keep(rf"Table~\ref{{tab:{m[1]}}}"), s)
    s = re.sub(r"\bFig\. (\d)", lambda m: keep(rf"Fig.~\ref{{fig:{m[1]}}}"), s)
    s = re.sub(r"https?://\S+", lambda m: keep(rf"\url{{{m[0]}}}"), s)
    s = re.sub(r"(?<=doi: )\S+(?=\.$)", lambda m: keep(rf"\url{{{m[0]}}}"), s)
    s = re.sub(r"(?<!\S)-(?= )", lambda m: keep("--"), s)  # a lone dash
    s = re.sub(r"(\[[\d.]+), (?=[\d.]+\])", lambda m: m[1] + keep(",~"), s)  # keep an interval on one line
    s = re.sub(r"(?<![\w.)-])-(?=\d)", lambda m: keep("$-$"), s)  # negative number
    s = re.sub(r"(?<=\d)-(?=\d)", "--", s)  # number range
    s = escape(s)
    s = re.sub(r'"([^"]*)"', r"``\1''", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"\*(.+?)\*", r"\\emph{\1}", s)
    while "\x00" in s:
        s = re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m[1])], s)
    return s


def table(n, caption, lines):
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    head, body = rows[0], rows[2:]
    wide = len(head) >= WIDE or sum("[" in c and "@" not in c for c in body[-1]) > 1
    env, width = ("table*", r"\textwidth") if wide else ("table", r"\columnwidth")
    out = [rf"\begin{{{env}}}[t]", rf"\caption{{{inline(caption)}}}", rf"\label{{tab:{n}}}", r"\centering\footnotesize" + ("" if wide else r"\setlength{\tabcolsep}{3pt}"),
           rf"\begin{{tabularx}}{{{width}}}{{l{'C' * (len(head) - 1)}}}", r"\toprule",
           " & ".join(inline(c) for c in head) + r" \\", r"\midrule"]
    for r in body:
        assert len(r) == len(head), r
        if not any(r[1:]):  # a row with only a first cell is a group title
            out.append(rf"\multicolumn{{{len(head)}}}{{l}}{{{inline(r[0])}}} \\")
        else:
            out.append(" & ".join("--" if c == "-" else inline(c) for c in r) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabularx}", rf"\end{{{env}}}"])


def convert(text):
    text = re.sub(r"(\*\*Fig\. \d\.\*\*.*?) <!-- (\S+) -->", r"\1 @@\2", text)  # keep the figure files
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    title = re.search(r"^# (.+)$", text, re.M)[1]
    abstract = re.search(r"^## Abstract\s+(.+?)\s+^## ", text, re.M | re.S)[1]
    body = text[text.index("## I. Introduction"):text.index("## References")]
    out = [HEAD % inline(title), r"\begin{abstract}", inline(abstract), r"\end{abstract}",
           r"\begin{IEEEkeywords}", KEYWORDS, r"\end{IEEEkeywords}", ""]
    blocks = [b.strip() for b in re.split(r"\n\s*\n", body) if b.strip()]
    while blocks:
        b = blocks.pop(0)
        lines = b.split("\n")
        if m := re.match(r"(##+) (?:[IVX]+|[A-Z])\. (.+)$", b):
            out.append(rf"\{'section' if m[1] == '##' else 'subsection'}{{{inline(m[2])}}}")
        elif m := re.match(r"\*\*Table (\d)\.\*\* (.+)$", b):
            out.append(table(m[1], m[2], blocks.pop(0).split("\n")))
        elif m := re.match(r"\*\*Fig\. (\d)\.\*\* (.+) @@(\S+)$", b):
            out.append("\n".join([r"\begin{figure}[t]", r"\centering",
                                  rf"\includegraphics[width=\columnwidth]{{figures/{Path(m[3]).name}}}",
                                  rf"\caption{{{inline(m[2])}}}", rf"\label{{fig:{m[1]}}}", r"\end{figure}"]))
        elif re.match(r"(1\.|-) ", b):
            env = "itemize" if b[0] == "-" else "enumerate"
            items = [r"\item " + inline(re.sub(r"^(\d\.|-) ", "", line)) for line in lines]
            out.append("\n".join([rf"\begin{{{env}}}", *items, rf"\end{{{env}}}"]))
        else:
            assert not re.match(r"[#|]", b), f"unhandled block: {b[:80]}"
            out.append(inline(b.replace("\n", " ")))
        out.append("")
    order = list(dict.fromkeys(KEY.findall(body)))  # first-citation order, as IEEE wants
    out += [r"\begin{thebibliography}{99}"] + [rf"\bibitem{{{k}}} {inline(REFS[k])}" for k in order]
    return "\n".join(out + [r"\end{thebibliography}", r"\end{document}", ""])


def _selftest():
    assert inline("**A** *b* 5% `<URL>` [@hasan]") == r"\textbf{A} \emph{b} 5\% \texttt{\textless{}URL\textgreater{}} \cite{hasan}"
    assert inline('"x" 2-3% (interval -0.2 to 0.6)') == r"``x'' 2--3\% (interval $-$0.2 to 0.6)"
    assert inline("Table 3, Fig. 1, two-column") == r"Table~\ref{tab:3}, Fig.~\ref{fig:1}, two-column"
    assert inline("11.4 [8.5, 14.5]") == "11.4 [8.5,~14.5]" and inline("`a-b`, - = no") == r"\texttt{a-\allowbreak b}, -- = no"
    assert inline("vol. 1, pp. 3-4, doi: 10.1/a-1-2_b.") == r"vol. 1, pp. 3--4, doi: \url{10.1/a-1-2_b}."


def main():
    _selftest()
    source = SRC.read_text(encoding="utf-8")
    tex = convert(source)
    OUT.mkdir(exist_ok=True)
    (OUT / "main.tex").write_text(tex, encoding="utf-8")
    with zipfile.ZipFile(OUT / "overleaf.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUT / "main.tex", "main.tex")
        for name in re.findall(r"figures/([\w.]+)", tex):
            z.write(FIGURES / name, f"figures/{name}")
    print(f"Saved {OUT}/main.tex and {OUT}/overleaf.zip, {tex.count(chr(92) + 'bibitem')} references")
    for todo in re.findall(r"<!-- (TODO.*?) -->", source, re.S):
        print("Still open:", todo)


if __name__ == "__main__":
    main()
