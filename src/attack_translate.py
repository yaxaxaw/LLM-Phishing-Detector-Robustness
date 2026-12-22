"""Translation attack: machine-translate every email of test_llm.csv into Russian or Kyrgyz.

Phishing and legitimate emails are both translated, so that a detector cannot
score well by flagging every non-English email. The model is NLLB-200 distilled
1.3B, run locally with beam search (4 beams).

NLLB translates sentences, not documents. Lines wrapped in the middle of a
sentence are joined first, then each line is split into sentences of at most
MAX_WORDS words. If a translation loses a <URL> or <EMAIL> tag, the text around
the tags is translated piece by piece and the tags are put back. The output is
lowercased like every cleaned email, except for the tags.

Finished emails are appended to data/attacks/translation_<lang>_raw.csv, so an
interrupted run continues where it stopped. The finished set goes to
data/attacks/translation_<lang>.csv.

Model files (5.5 GB) go to models/nllb-1.3B, revision 7be3e24664b38ce1cac29b8aeed6911aa0cf0576
of facebook/nllb-200-distilled-1.3B.

Run:  .venv/bin/python src/attack_translate.py --limit 3    # quick check, prints translations
      .venv/bin/python src/attack_translate.py              # both languages
"""
import argparse
import csv
import re
import time

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from llm_classify import ATTACKS, DATA, MAX_CHARS, lower_keep_tags, read_answers
from train_distilbert import DEVICE

MODEL = "models/nllb-1.3B"
LANGS = {"ru": "rus_Cyrl", "ky": "kir_Cyrl"}
MAX_WORDS = 40   # longer "sentences" (text without punctuation) are cut into pieces
EMAILS = 10      # emails translated and saved together
BATCH_TOKENS = 600  # sentences x longest sentence per model call; larger batches swap on 16 GB
TAG = re.compile(r"(<URL>|<EMAIL>)")


def join_wrapped(text):
    """Join a line with the next one when it is long and does not end a sentence (hard-wrapped mail)."""
    out = []
    glue = False
    for line in (raw.strip() for raw in text.split("\n")):
        if glue and line:
            out[-1] += " " + line
        else:
            out.append(line)
        glue = len(line) >= 50 and line[-1] not in ".!?:;>"
    return out


def sentences(line):
    out = []
    for s in re.split(r"(?<=[.!?])\s+", line):
        words = s.split()
        out += [" ".join(words[i:i + MAX_WORDS]) for i in range(0, len(words), MAX_WORDS)]
    return out


def has_words(s):
    return re.search(r"[^\W\d_]{2}", TAG.sub("", s)) is not None


def translate_all(texts, translate):
    """Translate emails; `translate` maps a list of sentences to a list of translations."""
    docs = [[sentences(line) for line in join_wrapped(t[:MAX_CHARS])] for t in texts]
    todo = {s for doc in docs for line in doc for s in line if has_words(s)}
    done = dict(zip(todo, translate(list(todo))))
    lost = [s for s, t in done.items() if sorted(TAG.findall(s)) != sorted(TAG.findall(t))]
    pieces = {p.strip() for s in lost for p in TAG.split(s) if has_words(p)}
    done_pieces = dict(zip(pieces, translate(list(pieces))))
    for s in lost:  # a tag inside a translated piece would be made up by the model: drop it
        parts = [p.strip() for p in TAG.split(s)]
        done[s] = " ".join(p if TAG.fullmatch(p) else TAG.sub("", done_pieces.get(p, p)) for p in parts if p)
    return [lower_keep_tags("\n".join(" ".join(done.get(s, s) for s in line) for line in doc)).strip() for doc in docs]


def load_translator():
    tok = AutoTokenizer.from_pretrained(MODEL, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, dtype=torch.float16).to(DEVICE).eval()
    model.generation_config.max_length = None  # max_new_tokens below is the limit

    def translate(sents, lang):
        lens = [len(ids) for ids in tok(sents)["input_ids"]] if sents else []
        order = sorted(range(len(sents)), key=lens.__getitem__)  # similar lengths together: less padding
        out = [""] * len(sents)
        while order:
            n = 1
            while n < len(order) and (n + 1) * lens[order[n]] <= BATCH_TOKENS:
                n += 1
            idx, order = order[:n], order[n:]
            x = tok([sents[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
            with torch.no_grad():
                y = model.generate(**x, forced_bos_token_id=tok.convert_tokens_to_ids(LANGS[lang]), num_beams=4,
                                   max_new_tokens=2 * x["input_ids"].shape[1] + 20)
            for i, t in zip(idx, tok.batch_decode(y, skip_special_tokens=True)):
                out[i] = t
            torch.mps.empty_cache()  # every new batch shape is cached otherwise
        return out
    return translate


def _selftest():
    long = "we would like to inform you that your account has been"
    assert join_wrapped(f"hi\n{long}\nlimited.\n\nbye") == ["hi", f"{long} limited.", "", "bye"]
    assert sentences("one two. three!") == ["one two.", "three!"] and sentences("") == []
    assert [len(s.split()) for s in sentences("w " * 90)] == [40, 40, 10]
    assert has_words("click <URL>") and not has_words("<URL> 123 -- <EMAIL>")
    # fake model: upper-cases, and loses the tag in one sentence
    fake = lambda ss: [s.replace("<URL>", "").upper() if s.startswith("go") else s.replace("click", "PRESS") for s in ss]
    assert translate_all(["click <URL> now.\n<URL>\ngo to <URL> today"], fake) == ["press <URL> now.\n<URL>\ngo to <URL> today"]


def run_lang(lang, clean, rows, translate):
    raw_path = ATTACKS / f"translation_{lang}_raw.csv"
    done = set(read_answers(raw_path)["idx"])
    if raw_path.exists() and not raw_path.read_bytes().endswith(b"\n"):
        with open(raw_path, "a") as f:
            f.write("\n")  # finish a line cut off by a crash
    todo = [i for i in rows if i not in done]
    print(f"translation_{lang}: {len(done)} done, {len(todo)} to go", flush=True)
    with open(raw_path, "a", newline="") as f:
        w = csv.writer(f)
        if not raw_path.stat().st_size:
            w.writerow(["idx", "answer", "seconds"])
        start = time.time()
        for k in range(0, len(todo), EMAILS):
            chunk = todo[k:k + EMAILS]
            t0 = time.time()
            answers = translate_all([clean.at[i, "text"] for i in chunk], lambda s: translate(s, lang))
            for i, a in zip(chunk, answers):
                w.writerow([i, a, round((time.time() - t0) / len(chunk), 2)])
            f.flush()
            n = k + len(chunk)
            print(f"  {n}/{len(todo)}  ETA {(time.time() - start) / n * (len(todo) - n) / 60:.0f} min", flush=True)
    return read_answers(raw_path).set_index("idx")["answer"].loc[list(rows)]


def main():
    _selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", choices=list(LANGS), default=list(LANGS))
    ap.add_argument("--limit", type=int, help="only the first N emails of each class, printed (quick check)")
    args = ap.parse_args()
    clean = pd.read_csv(DATA / "test_llm.csv")
    rows = clean.groupby("label").head(args.limit).index if args.limit else clean.index
    translate = load_translator()
    for lang in args.langs:
        new = run_lang(lang, clean, rows, translate)
        if args.limit:
            for i in rows:
                print(f"\n=== {i} ORIGINAL ===\n{clean.at[i, 'text'][:500]}\n--- {i} {lang} ---\n{new[i][:500]}")
            continue  # quick checks do not write the attacked set
        assert new.notna().all() and (new.str.len() > 0).all()
        out = ATTACKS / f"translation_{lang}.csv"
        clean.assign(text=new).to_csv(out, index=False)
        cyr = new.str.count(r"[а-яёңөү]") / new.str.count(r"[^\W\d_]").clip(lower=1)
        print(f"Saved {out}: {len(new)} emails, {int((cyr < 0.5).sum())} with less than half Cyrillic letters, "
              f"length ratio {new.str.len().sum() / clean['text'].str[:MAX_CHARS].str.len().sum():.2f}")


if __name__ == "__main__":
    main()
