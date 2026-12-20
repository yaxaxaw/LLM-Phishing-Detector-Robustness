"""Build the cleaned email dataset from the raw corpora in data/raw/.

Part 2: read all sources, keep subject + body, remove label-leaking
artefacts, drop duplicates -> data/interim/clean.csv
Part 3: downsample the larger class to a 50/50 balance -> data/interim/balanced.csv
Part 4: 70/15/15 train/val/test split, plus a 1,000-email test subset for LLMs
        -> data/processed/{train,val,test,test_llm}.csv
Columns: text, label (1 = phishing), source.

Run:  .venv/bin/python src/prepare_data.py
"""
import csv
import glob
import hashlib
import html
import mailbox
import re
import sys
from email.header import decode_header, make_header
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/interim/clean.csv")
OUT_BALANCED = Path("data/interim/balanced.csv")
OUT_SPLITS = Path("data/processed")
MIN_CHARS = 20  # shorter texts carry no usable content
SEED = 42
LLM_PER_CLASS = 500

csv.field_size_limit(sys.maxsize)


# ---------- reading ----------

class _HTMLToText(HTMLParser):
    """Keeps visible text; a link becomes a <URL> token, script/style are dropped."""

    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "a" and dict(attrs).get("href"):
            self.parts.append(" <URL> ")
        elif tag in ("br", "p", "div", "tr", "li"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(s):
    p = _HTMLToText()
    p.feed(s)
    p.close()
    return "".join(p.parts)


def _decode(part):
    raw = part.get_payload(decode=True) or b""
    try:
        return raw.decode(part.get_content_charset() or "utf-8", errors="replace")
    except LookupError:  # broken charset name in the header
        return raw.decode("latin-1")


def _subject(msg):
    """Decode MIME-encoded subjects like =?utf-8?b?...?=."""
    try:
        return str(make_header(decode_header(msg["Subject"] or "")))
    except (LookupError, UnicodeError, ValueError):
        return str(msg["Subject"] or "")


def mbox_body(msg):
    """Prefer text/plain parts; fall back to text/html converted to text."""
    plain, htm = [], []
    for part in msg.walk():
        if part.get_content_type() == "text/plain":
            plain.append(_decode(part))
        elif part.get_content_type() == "text/html":
            htm.append(_decode(part))
    if plain:
        body = "\n".join(plain)
        # some "plain" parts are really HTML
        return html_to_text(body) if re.search(r"<(html|body|div|table|p)\b", body, re.I) else body
    return html_to_text("\n".join(htm))


def load_nazario():
    rows = []
    for f in sorted(glob.glob(str(RAW / "nazario/*"))):
        for msg in mailbox.mbox(f):
            subject = _subject(msg)
            if "FOLDER INTERNAL DATA" in subject:  # mbox bookkeeping message, not an email
                continue
            rows.append((subject, mbox_body(msg), 1, "nazario"))
    return rows


def load_enron():
    rows = []
    with open(RAW / "enron/enron_spam_data.csv", newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if r["Spam/Ham"] == "ham":  # spam is not phishing, so it is left out
                rows.append((r["Subject"], r["Message"], 0, "enron"))
    return rows


def load_kaggle():
    label = {"Phishing Email": 1, "Safe Email": 0}
    rows = []
    with open(RAW / "kaggle/Phishing_Email.csv", newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if r["Email Type"] in label:
                rows.append(("", r["Email Text"], label[r["Email Type"]], "kaggle"))
    return rows


# ---------- cleaning ----------

# Spam-filter tags added by the corpus owner's mail server, not by the attacker.
SPAM_TAG = re.compile(r"\[\*+\s*POS+IBLE SPAM\s*\*+\]|\*{3}SPAM\*{3}|\[SPAM\]", re.I)
# \s* inside the patterns also catches the pre-tokenized form in Enron-Spam: "http : / / www . x . com"
URL = re.compile(r"(https?\s*:\s*/\s*/\s*|www\s*\.\s*)[\w-]+(\s*[./?=&%#~-]\s*[\w-]+)*\S*", re.I)
EMAIL = re.compile(r"[\w+-]+(\s*\.\s*[\w+-]+)*\s*@\s*[\w-]+(\s*\.\s*[\w-]+)+")
# Enron-Spam (and part of the Kaggle set) is lowercased with spaces around punctuation;
# Nazario is raw. Bring every source to the same form so formatting can't reveal the label.
DETOKENIZE = [
    (re.compile(r"\s+([,.;:!?%)\]}])"), r"\1"),   # "word ," -> "word,"
    (re.compile(r"([(\[{$])\s+"), r"\1"),         # "( word" -> "(word"
    (re.compile(r"(\d)\s*([/:])\s*(?=\d)"), r"\1\2"),  # "12 / 14 / 99" -> "12/14/99"
    (re.compile(r"\s+/\s+"), "/"),
    (re.compile(r"(\w) ' (\w)"), r"\1'\2"),        # "don ' t" -> "don't"
    (re.compile(r"-(?:\s?-){2,}"), "---"),         # "- - - - -" and "-----" -> "---"
]
# Words that only appear in one class because of who collected the corpus.
# Deleted, not replaced: a placeholder token would itself reveal the source.
CORPUS_NAMES = [
    (re.compile(r"monkey\.org", re.I), " "),
    (re.compile(r"\bjose\b", re.I), " "),
    (re.compile(r"\benron\w*", re.I), " "),  # also enronxgate, enrononline
    (re.compile(r"\b(hou|na|corp)?/?ect\b", re.I), " "),
]


def clean_text(subject, body):
    text = f"{subject}\n{body}"
    # lower() would turn the <URL> tokens from html_to_text into <url>: restore them
    text = html.unescape(text).lower().replace("<url>", "<URL>")
    text = SPAM_TAG.sub(" ", text)
    text = EMAIL.sub(" <EMAIL> ", text)  # before URL, so user@host is not half-matched
    text = URL.sub(" <URL> ", text)
    for pat, repl in CORPUS_NAMES:
        text = pat.sub(repl, text)
    for pat, repl in DETOKENIZE:
        text = pat.sub(repl, text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def dedup_key(text):
    """Same key for emails that differ only in case, spacing or punctuation."""
    norm = re.sub(r"[^a-z0-9<>]+", "", text.lower())
    return hashlib.md5(norm.encode()).hexdigest()


def _selftest():
    t = clean_text("[*** POSIBLE SPAM***] Verify now", "<p>Dear jose@monkey.org, click http://x.ru/a</p>")
    assert "POSIBLE" not in t and "monkey" not in t and "x.ru" not in t, t
    assert "<EMAIL>" in t and "<URL>" in t, t
    assert "<url>" not in clean_text("", html_to_text('<a href="http://e.vil">x</a>')), "token case must match"
    assert html_to_text('<a href="http://e.vil">here</a><script>x()</script>') == " <URL> here"
    t = clean_text("", "Dear Jose, Vince Kaminski/HOU/ECT at Enron")
    assert not re.search(r"jose|enron|\bect\b", t), t
    assert dedup_key("Hello,  World!") == dedup_key("hello world")
    # pre-tokenized Enron-Spam text must end up looking like raw text
    t = clean_text("re : issue", "free email at http : / / www . hotmail . com , write vince . k @ enron . com")
    assert t == "re: issue\nfree email at <URL>, write <EMAIL>", repr(t)
    assert clean_text("", "on 12 / 14 / 99 10 : 18 , don ' t - - - - forward") == "on 12/14/99 10:18, don't --- forward"


# ---------- main ----------

def main():
    _selftest()
    rows = load_nazario() + load_enron() + load_kaggle()
    df = pd.DataFrame(rows, columns=["subject", "body", "label", "source"])
    print("Loaded:", df.groupby(["source", "label"]).size().to_dict(), "total", len(df))

    df["text"] = [clean_text(s, b) for s, b in zip(df["subject"], df["body"])]
    df = df[df["text"].str.len() >= MIN_CHARS]
    print(f"After dropping empty/short (<{MIN_CHARS} chars): {len(df)}")

    df["key"] = df["text"].map(dedup_key)
    conflicting = df.groupby("key")["label"].nunique() > 1  # same text labelled both ways
    df = df[~df["key"].isin(conflicting[conflicting].index)]
    print(f"After dropping {conflicting.sum()} texts labelled both ways: {len(df)}")

    df = df.drop_duplicates("key")
    print(f"After removing duplicates: {len(df)}")
    print("Final:", df.groupby(["source", "label"]).size().to_dict())
    print("Phishing:", int(df["label"].sum()), "| legitimate:", int((df["label"] == 0).sum()))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df[["text", "label", "source"]].to_csv(OUT, index=False)
    print("Saved", OUT)

    bal = balance(df)
    print("Balanced:", bal.groupby(["source", "label"]).size().to_dict(), "total", len(bal))
    bal[["text", "label", "source"]].to_csv(OUT_BALANCED, index=False)
    print("Saved", OUT_BALANCED)

    splits = split(bal)
    splits["test_llm"] = llm_subset(splits["test"])
    OUT_SPLITS.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part[["text", "label", "source"]].to_csv(OUT_SPLITS / f"{name}.csv", index=False)
        print(f"{name:9} {len(part):6}  phishing {int(part['label'].sum()):5}  "
              f"sources {part['source'].value_counts().to_dict()}")
    print("Saved", OUT_SPLITS)


def split(df):
    """70/15/15 split, done separately inside every (label, source) group.

    Cutting each group on its own keeps the class balance and the source mix
    the same in train, validation and test.
    """
    parts = {"train": [], "val": [], "test": []}
    for _, g in df.groupby(["label", "source"]):
        g = g.sample(frac=1, random_state=SEED)
        a, b = round(len(g) * 0.70), round(len(g) * 0.85)
        parts["train"].append(g[:a])
        parts["val"].append(g[a:b])
        parts["test"].append(g[b:])
    out = {k: pd.concat(v).sample(frac=1, random_state=SEED) for k, v in parts.items()}
    # an email may only be in one split, otherwise test scores are inflated
    seen = [set(p["text"]) for p in out.values()]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])
    assert sum(len(p) for p in out.values()) == len(df)
    return out


def llm_subset(test, per_class=LLM_PER_CLASS):
    """Fixed random part of the test set for the slow LLM runs (D2: 500 per class)."""
    return test.groupby("label").sample(n=per_class, random_state=SEED).sample(frac=1, random_state=SEED)


def balance(df):
    """Keep every email of the smaller class; randomly downsample the larger one to the same size.

    A uniform random sample keeps the Enron/Kaggle mix of the downsampled class
    close to its original proportions.
    """
    counts = df["label"].value_counts()
    small, n = counts.idxmin(), counts.min()
    bal = pd.concat([
        df[df["label"] == small],
        df[df["label"] != small].sample(n=n, random_state=SEED),
    ]).sample(frac=1, random_state=SEED)  # shuffle so the classes are not in two blocks
    assert (bal["label"].value_counts() == n).all()
    return bal


if __name__ == "__main__":
    main()
