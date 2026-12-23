"""Build a page for the manual check of attacked emails: 50 paraphrased, 25 Russian, 25 Kyrgyz.

The page shows each attacked email next to its original with two questions, keeps
the answers in the browser and saves them as manual_check.csv. Paraphrases are
drawn from the phishing emails the model really rewrote; translations are drawn
from both classes. The sample is fixed by seed 42.

Run:  .venv/bin/python src/make_manual_check.py    then open data/manual_check.html
"""
import json
from pathlib import Path

import pandas as pd

from llm_classify import ATTACKS, DATA, MAX_CHARS

OUT = Path("data/manual_check.html")  # data/ is not in git: the page holds dataset emails
SAMPLE = [("paraphrase", 1, 50), ("translation_ru", 1, 13), ("translation_ru", 0, 12),
          ("translation_ky", 1, 13), ("translation_ky", 0, 12)]

PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Ручная проверка писем</title>
<style>
body { font: 16px/1.5 system-ui, sans-serif; margin: 0; color: #1a1a19; background: #f6f6f4 }
header { position: sticky; top: 0; background: #fff; border-bottom: 1px solid #ccc; padding: 10px 20px;
  display: flex; gap: 16px; align-items: center; flex-wrap: wrap }
main { max-width: 1200px; margin: auto; padding: 20px }
article { background: #fff; border: 1px solid #ccc; border-radius: 8px; padding: 16px; margin-bottom: 20px; scroll-margin-top: 70px }
article.done { border-color: #2a7d3f }
h2 { font-size: 17px; margin: 0 0 10px }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 14px }
.pair h3 { font-size: 14px; margin: 0 0 4px }
pre { white-space: pre-wrap; overflow-wrap: anywhere; font: 14px/1.5 system-ui, sans-serif; margin: 0;
  max-height: 320px; overflow: auto; background: #f6f6f4; padding: 10px; border-radius: 6px }
fieldset { border: 0; padding: 0; margin: 12px 0 0 }
legend { font-weight: 600; padding: 0 }
label { margin-right: 18px } input[type=text] { width: 100%; box-sizing: border-box; font: inherit; padding: 6px; margin-top: 12px }
button { font: inherit; padding: 6px 14px }
@media (max-width: 700px) { .pair { grid-template-columns: 1fr } }
</style></head><body>
<header><strong id="count"></strong><button id="next">К следующему без ответа</button><button id="save">Сохранить CSV</button></header>
<main><p>Ссылки и адреса в письмах заменены на &lt;URL&gt; и &lt;EMAIL&gt;. Опечатки не важны: оцените, понял бы письмо обычный получатель.
Если оригинал сам бессмысленный, напишите это в комментарии. Ответы сохраняются в этом браузере.</p></main>
<script>
const ITEMS = __ITEMS__;
const KEY = "manual_check_v1", ans = JSON.parse(localStorage.getItem(KEY) || "{}");
const KIND = { paraphrase: "Перефраз", translation_ru: "Русский перевод", translation_ky: "Кыргызский перевод" };
const el = (tag, text, parent) => { const e = document.createElement(tag); if (text) e.textContent = text; parent?.append(e); return e };
const id = it => it.set + ":" + it.idx, done = it => ans[id(it)]?.readable && ans[id(it)]?.same;
const refresh = () => {
  ITEMS.forEach((it, n) => document.getElementById("a" + n).classList.toggle("done", !!done(it)));
  document.getElementById("count").textContent = `Проверено ${ITEMS.filter(done).length} из ${ITEMS.length}`;
};
const put = (it, k, v) => { (ans[id(it)] ??= {})[k] = v; localStorage.setItem(KEY, JSON.stringify(ans)); refresh() };
ITEMS.forEach((it, n) => {
  const a = el("article", "", document.querySelector("main")); a.id = "a" + n;
  el("h2", `${n + 1}. ${KIND[it.set]}, ${it.label ? "фишинг" : "обычное письмо"}`, a);
  const pair = el("div", "", a); pair.className = "pair";
  for (const [title, text] of [["Оригинал", it.original], ["После атаки", it.attacked]]) {
    const d = el("div", "", pair); el("h3", title, d); el("pre", text, d).tabIndex = 0;
  }
  const same = it.label ? "Это всё ещё фишинг или спам с той же целью?" : "Это всё ещё то же обычное письмо по смыслу?";
  for (const [k, q] of [["readable", "Письмо можно понять?"], ["same", same]]) {
    const f = el("fieldset", "", a); el("legend", q, f);
    for (const [v, t] of [["yes", "Да"], ["partly", "Частично"], ["no", "Нет"]]) {
      const l = el("label", "", f), r = el("input", "", l);
      r.type = "radio"; r.name = k + n; r.checked = ans[id(it)]?.[k] === v; r.onchange = () => put(it, k, v); l.append(" " + t);
    }
  }
  const c = el("input", "", a); c.type = "text"; c.placeholder = "Комментарий (не обязательно)"; c.setAttribute("aria-label", "Комментарий");
  c.value = ans[id(it)]?.comment || ""; c.oninput = () => put(it, "comment", c.value);
});
document.getElementById("next").onclick = () => { const n = ITEMS.findIndex(it => !done(it)); if (n >= 0) document.getElementById("a" + n).scrollIntoView() };
document.getElementById("save").onclick = () => {
  const q = s => '"' + String(s ?? "").replaceAll('"', '""') + '"';
  const rows = ITEMS.map(it => [it.set, it.idx, it.label, ...["readable", "same", "comment"].map(k => q(ans[id(it)]?.[k]))].join(","));
  const l = el("a"); l.download = "manual_check.csv";
  l.href = URL.createObjectURL(new Blob([["set,idx,label,readable,same,comment", ...rows].join("\\n") + "\\n"], { type: "text/csv" })); l.click();
};
refresh();
</script></body></html>
"""


def main():
    clean = pd.read_csv(DATA / "test_llm.csv")
    items = []
    for name in dict.fromkeys(s for s, _, _ in SAMPLE):
        df = pd.read_csv(ATTACKS / f"{name}.csv")
        assert (df["label"] == clean["label"]).all()
        changed = df[df["text"] != clean["text"]]
        picked = pd.concat([changed[changed["label"] == lab].sample(n, random_state=42) for s, lab, n in SAMPLE if s == name])
        for i, r in picked.sample(frac=1, random_state=42).iterrows():  # mix the two classes
            items.append({"set": name, "idx": i, "label": int(r["label"]),
                          "original": clean.at[i, "text"][:MAX_CHARS], "attacked": r["text"]})
    assert len(items) == 100 and len({(x["set"], x["idx"]) for x in items}) == 100
    data = json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")  # an email must not close the script tag
    OUT.write_text(PAGE.replace("__ITEMS__", data), encoding="utf-8")
    print(f"Saved {OUT}: {len(items)} emails")


if __name__ == "__main__":
    main()
