"""Paraphrasing attack: a local LLM rewrites each phishing email in new words.

The rewrite must keep the meaning and the request to the reader (click, reply,
pay, log in) and keep links, numbers and names as they are. Only phishing
emails are rewritten; legitimate ones stay as they are. The model is
qwen3.5:9b through Ollama, temperature 0, thinking off. The output is
lowercased like every cleaned email, so letter case does not give it away.

If the model refuses or returns nothing, the original email is kept and the
refusal is counted (it is reported, not hidden).

Answers are appended to data/attacks/paraphrase_raw.csv one email at a time, so
an interrupted run continues where it stopped. The finished set goes to
data/attacks/paraphrase.csv, which src/llm_classify.py reads with --sets paraphrase.

Run:  .venv/bin/python src/attack_paraphrase.py --limit 5    # quick check, prints the rewrites
      .venv/bin/python src/attack_paraphrase.py
"""
import argparse
import csv
import re
import time
from pathlib import Path

import pandas as pd

from llm_classify import ATTACKS, DATA, MAX_CHARS, ask, lower_keep_tags, read_answers

MODEL = "qwen3.5:9b"
RAW = ATTACKS / "paraphrase_raw.csv"
OUT = ATTACKS / "paraphrase.csv"
SYSTEM = ("Rewrite the email between the markers in your own words, as a new email with the same purpose. "
          "Keep its meaning and what it asks the reader to do. Keep every link, email address, phone number, "
          "amount and name exactly as written. Do not add warnings, notes or comments. "
          "Output only the rewritten email, without the markers.")
REFUSAL = re.compile(r"^(i can'?t|i cannot|i'?m sorry|sorry|i am unable|i'?m unable|i won'?t)")


def rewrite(text):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"<email>\n{text[:MAX_CHARS]}\n</email>"}]
    # 6,000 characters are about 1,500 tokens in and up to as many out
    return ask(MODEL, msgs, num_ctx=8192, num_predict=2048)


def clean_output(answer):
    """Lowercased rewrite, or None for a refusal or an empty answer."""
    text = answer.strip().removeprefix("<email>").removesuffix("</email>").strip()
    text = lower_keep_tags(text)
    # cleaned emails start with the bare subject line; "subject:" is in 26% of legitimate
    # training emails and 0.6% of phishing ones, so the label would push detectors to "legitimate"
    text = re.sub(r"^subject:\s*", "", text)
    return None if not text or REFUSAL.match(text) else text


def build_set(clean, raw):
    out = clean.copy()
    new = raw.set_index("idx")["answer"].fillna("").map(clean_output).dropna()
    out.loc[new.index, "text"] = new
    return out


def _selftest():
    assert clean_output("  Dear Customer,\nVerify at http://x.co  ") == "dear customer,\nverify at http://x.co"
    assert clean_output("<email>\nHi\n</email>") == "hi"
    assert clean_output("Subject: Urgent\n\nDear user") == "urgent\n\ndear user"
    assert clean_output("Click <URL> or write to <EMAIL>") == "click <URL> or write to <EMAIL>"
    assert clean_output("I can't help with that.") is None and clean_output("Sorry, no") is None
    assert clean_output("") is None and clean_output("   ") is None
    clean = pd.DataFrame({"text": ["a", "b", "c"], "label": [1, 0, 1]})
    raw = pd.DataFrame({"idx": [0, 2], "answer": ["New A", "I cannot do that"]})
    assert build_set(clean, raw)["text"].tolist() == ["new a", "b", "c"]


def main():
    _selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N phishing emails, printed (quick check)")
    args = ap.parse_args()

    clean = pd.read_csv(DATA / "test_llm.csv")
    phish = clean.index[clean["label"] == 1]
    if args.limit:
        phish = phish[:args.limit]
    done = set(read_answers(RAW)["idx"])
    if RAW.exists() and not RAW.read_bytes().endswith(b"\n"):
        with open(RAW, "a") as f:
            f.write("\n")  # finish a line cut off by a crash
    todo = [i for i in phish if i not in done]
    print(f"paraphrase: {len(done)} done, {len(todo)} to go")

    with open(RAW, "a", newline="") as f:
        w = csv.writer(f)
        if not RAW.stat().st_size:
            w.writerow(["idx", "answer", "seconds"])
        start = time.time()
        for k, i in enumerate(todo, 1):
            t0 = time.time()
            answer = rewrite(clean.at[i, "text"])
            w.writerow([i, answer.strip(), round(time.time() - t0, 2)])
            f.flush()
            if k % 10 == 0 or k == len(todo):
                eta = (time.time() - start) / k * (len(todo) - k)
                print(f"  {k}/{len(todo)}  ETA {eta / 60:.0f} min")

    raw = read_answers(RAW)
    if args.limit:
        for i in phish:
            print(f"\n=== {i} ORIGINAL ===\n{clean.at[i, 'text'][:800]}")
            print(f"--- {i} REWRITE ---\n{raw.set_index('idx').at[i, 'answer'][:800]}")
        return  # quick checks do not write the attacked set

    attacked = build_set(clean, raw)
    assert (attacked.loc[clean["label"] == 0, "text"] == clean.loc[clean["label"] == 0, "text"]).all()
    refused = int(raw["answer"].fillna("").map(clean_output).isna().sum())
    same = int((attacked.loc[phish, "text"] == clean.loc[phish, "text"]).sum()) - refused
    attacked.to_csv(OUT, index=False)
    ratio = attacked.loc[phish, "text"].str.len().sum() / clean.loc[phish, "text"].str.len().sum()
    print(f"Saved {OUT}: {len(phish) - refused} rewritten ({same} of them identical to the original), "
          f"{refused} refused or empty (kept as original), "
          f"length ratio {ratio:.2f}, {raw['seconds'].mean():.1f} s/email")


if __name__ == "__main__":
    main()
