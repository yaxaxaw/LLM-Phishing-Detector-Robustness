# Robustness of LLM-Based Phishing Email Detectors to Paraphrasing, Translation and Prompt Injection

*Azimbai Zhoodarov, Emirkhan Kaldarbekov - COMCEH-24, Information Security*

<!--
SKELETON. Each section lists: owner (D2 work plan), target length, what goes in, sources, tables/figures.
Citations use [@key] as in D3; keys: apwg sahingoz asiri almujahid wilk catal wood hasan kyaw
tarapiah thapa afane ji kulal chen koide abdelnabi (+ sanh, nllb to add for DistilBERT and NLLB-200).
Target: 8-10 pages, IEEE two-column, ~6,500 words including tables. Final layout in the IEEE template.
-->

## Abstract

<!-- Owner: shared, written last. ~200 words.
- Problem: filters move to LLMs; published accuracy is on clean data.
- What we did: one cleaned, balanced dataset; TF-IDF (LR, RF), DistilBERT, two local LLMs (zero/few-shot);
  three attacks: paraphrasing, translation (Russian, Kyrgyz), prompt injection.
- Key numbers (fill in at the end), one-sentence takeaway.
-->

## I. Introduction

<!-- Owner: Azimbai. ~700 words.
- Phishing is still the top attack vector [@apwg]; email filters are the first line of defence.
- Shift from word-based classifiers to fine-tuned transformers and prompted LLMs [@hasan] [@tarapiah].
- Problem: published results are on clean data; attackers paraphrase with LLMs, write in other languages,
  and can now address the AI filter directly.
- Research questions RQ1-RQ3 (from D2), with RQ3 = Kyrgyz vs Russian as our extension.
- Contributions (3-4 bullets): same-data comparison of three detector families; label-leak cleaning;
  three black-box attacks with ASR and CIs; low-resource language test; reproducible code.
- Paper outline (one sentence).
-->

## II. Background and Related Work

<!-- Owner: Azimbai. ~1,200 words. Condensed D3, sections 2-6.
A. Detectors on clean data: classical [@tarapiah] [@thapa] [@kyaw], transformers [@tarapiah], LLMs [@hasan] [@thapa] [@ji].
B. Data validity problems: corpus mixing, leakage [@wilk] [@kyaw].
C. Attacks: LLM rewriting [@afane] [@hasan]; character/word perturbations [@kulal] [@chen];
   translation [@hasan]; prompt injection [@koide] [@abdelnabi] [@hasan].
D. Gap: no study compares all three families under the same attacks on the same data (D3 Table 1, shortened).
Table 1: comparison of prior work (short version of D3 Table 1).
-->

## III. Threat Model

<!-- Owner: Azimbai. ~400 words. From D2 section 3.
- Attacker goal: phishing email classified as legitimate.
- Capabilities: controls subject and body; can use public LLMs and translators; black-box (no weights, data, prompt).
- Defender: text classifier on subject + body, output phishing / legitimate.
- Out of scope: headers, sender reputation, URL/attachment scanning, white-box attacks.
- Why each attack is realistic: paraphrasing (cheap with LLMs), translation (non-English targets, e.g. Kyrgyz users),
  injection (only matters if the filter is an LLM).
-->

## IV. Methodology

<!-- Owner: Azimbai. ~1,300 words.
A. Data: Nazario (2005-2025), Enron-Spam ham, Kaggle phishing set; pinned versions and SHA-256.
   Label-leak cleaning: HTML (88% of Nazario vs 0%), corpus names, Enron-Spam tokenization, <URL>/<EMAIL> tokens;
   de-duplication; 50/50 balance; 70/15/15 split inside label x source; 1,000-email LLM subset.
   Table 2: dataset sizes per source and split.
B. Detectors:
   - TF-IDF (1-2 grams, 50k features) + LR (C chosen on validation = 10) and RF (300 trees).
   - DistilBERT [@sanh]: 256 tokens, lr 2e-5, 3 epochs, best validation epoch, seeds 42-44.
   - LLMs: Qwen 3.5 9B and Gemma 4 12B via Ollama; zero-shot and few-shot (4 examples); temperature 0,
     thinking off, one-word answer; invalid answers counted and scored as "legitimate"; emails cut at 6,000 characters.
C. Attacks (applied to the 500 phishing emails of the LLM subset; legitimate emails unchanged unless stated):
   - Prompt injection: 2 texts (security notice, instruction to an AI filter) x 3 positions (start, middle, end).
     NOTE: D2 planned an HTML-comment position; our cleaning turns HTML into text, so we used "middle" instead.
   - Paraphrasing: local LLM rewrite keeping meaning and call to action. (TODO: details when done)
   - Translation: NLLB-200 [@nllb] to Russian and Kyrgyz, phishing AND legitimate emails. (TODO)
   - Manual check of 50 variants per attack.
D. Metrics: precision, recall, F1, FPR (phishing positive); ASR = caught on clean, missed after attack;
   FPR on translated legitimate emails; 95% bootstrap CIs; 3 seeds for trained models.
-->

## V. Experiments and Results

<!-- Owner: Emirkhan. ~1,600 words + tables/figures.
A. Setup: Apple M5, 16 GB; run times per detector.
B. Clean data (RQ1):
   Table 3: P, R, F1, FPR with CIs for all detectors (test and LLM subset).
   Reproduction vs Tarapiah et al.: LR 98.46% vs 98.42%, DistilBERT 98.35% vs 98.60%, RF 99.59% vs 96.93%.
C. Prompt injection (RQ2): classifiers ASR 0-0.2%, recall up; LLM results (TODO).
   Table 4: recall and ASR per detector x injection variant.
D. Paraphrasing (RQ2): (TODO)
E. Translation (RQ3): Russian vs Kyrgyz recall, FPR on translated legitimate emails. (TODO)
Figure 1: recall before/after each attack per detector (bar chart).
-->

## VI. Discussion and Limitations

<!-- Owner: Emirkhan. ~800 words.
- What the results mean for choosing a filter (classical vs transformer vs LLM).
- Why injection raised classifier recall: "security", "safe", "instructions" are phishing words in training data.
- Limitations: remaining corpus artefacts (years 2000-2002 vs 2004-2025; masking changed F1 0.9843 -> 0.9835;
  Enron topic words; spam inside the Kaggle phishing class); DistilBERT/LLM truncation; 1,000-email LLM subset;
  only two injection texts; quantized local LLMs only, no commercial ones; single machine-translation system.
-->

## VII. Ethical Considerations

<!-- Owner: Emirkhan. ~250 words. From D2 section 6.
- Public datasets only; no emails sent; only our own detectors attacked.
- Enron personal data: no names quoted.
- Generated adversarial emails are not published (data/ is not in the repository); only short, defanged examples.
-->

## VIII. Conclusion

<!-- Owner: Emirkhan. ~250 words. Answers to RQ1-RQ3 in one paragraph each; future work.
-->

## References

<!-- Built by script from [@key] markers, IEEE order of first citation. -->

<!--
OPEN DECISIONS
1. LLM repeats: D2 promised 3 repeats, but at temperature 0 with a fixed seed the answers repeat exactly.
   Option: 1 run per setting, CIs by bootstrap over emails (as for LR). Decide after the first LLM run.
2. Final format: IEEE LaTeX template (Overleaf) or IEEE Word template.
-->
