# D3 working notes, part 1 (Emirkhan Kaldarbekov)

Five sources read for the first half of the literature review. Each entry: what the paper did, the numbers we may cite, weaknesses, and why it matters for our project. These notes are raw material for D3, not the final text.

---

## [1] Hasan et al., 2025 (LLM-PEA)

N. Hasan, P. BusiReddyGari, H. Zhao, Y. Ren, J. Xu and S. Zhang, "Phishing Email Detection Using Large Language Models," arXiv:2512.10104, Dec. 2025.
(v1 was titled "LLM-PEA: Leveraging Large Language Models Against Phishing Email Attacks", which is the title in the assignment.)

- **Data:** Kaggle "Phishing email detection" set (Chakraborty, 2023). Balanced subset of 2,000 emails; imbalanced subset of 200 (90:10).
- **Detectors:** GPT-4o, Claude Sonnet 4, Grok-3; structured, zero-shot and chain-of-thought prompts. No open models, no classical ML.
- **Attacks:** all three of ours. GPT-4o rewrites of 189 phishing emails; 6 prompt-injection templates (1,134 cases); translation into Bangla, Chinese and Hindi.
- **Numbers:** balanced accuracy 95% (GPT-4o), 94% (Claude), 88% (Grok-3). Rewrite attack success rate 4.2% / 12.7% / 0%. Prompt injection ASR 1.1%-2.9% over all templates. Translation mostly raised the **false-positive rate** on legitimate emails: Claude went from 2.4% in English to 24.1% on average across the three languages.
- **Weaknesses:** only 9 phishing emails per language; the adversarial set keeps only emails all three models already caught; no confidence intervals or repeated runs; no defence tested; the conclusion's "10-40%" ASR is not backed by any table.
- **For us:** closest paper to ours. Its multilingual result supports our decision to translate legitimate emails too. Gaps we fill: open local models, classical ML and DistilBERT on the same data, a low-resource language (Kyrgyz), larger test sets, repeated runs.

## [2] Ji and Kim, 2025

F. Ji and D. Kim, "How Can We Effectively Use LLMs for Phishing Detection?: Evaluating the Effectiveness of Large Language Model-based Phishing Detection Models," arXiv:2511.09606, Nov. 2025.

- **Important:** this paper is about phishing **websites** (URL, screenshot, HTML, logo), not emails.
- **Data:** 19,131 phishing sites (253 brands) from APWG eCrime Exchange, Jan-Sep 2024; 243 benign sites.
- **Detectors:** GPT-4.1, Gemini 2.0 Flash, open VLMs (Qwen2.5-VL-7B, Llama 3.2 Vision 11B, Janus-Pro-7B, DeepSeek-VL2-tiny); deep-learning baselines Phishpedia and PhishIntention.
- **Numbers:** GPT detected 93.86% of phishing sites, Gemini 90.47%, Phishpedia 35.23%. On benign sites the DL baseline was better (Phishpedia 97.53% correct vs GPT 74.90%). Higher temperature lowered performance.
- **Adversarial tests:** none.
- **For us:** related work only. Two useful points: LLMs catch more phishing but raise more false alarms than specialised models, and temperature 0 works best (we will use it).

## [3] Tarapiah et al., 2025

S. Tarapiah, L. Abbas, O. Mardawi, S. Atalla, Y. Himeur and W. Mansoor, "Evaluating the Effectiveness of Large Language Models (LLMs) Versus Machine Learning (ML) in Identifying and Detecting Phishing Email Attempts," *Algorithms*, vol. 18, no. 10, art. 599, 2025, doi: 10.3390/a18100599.

- **Data:** merged corpora including Enron (the same Enron-Spam numbers as ours: 16,545 ham), Nazario, SpamAssassin, Nigerian Fraud, TREC-06, LingSpam; reduced to about 26,365 emails.
- **Detectors:** 7 classical models on TF-IDF (1-2 grams, 20k features); "LLMs" here means **fine-tuned small transformers** (DistilBERT, ALBERT, BERT-Tiny, ELECTRA, MiniLM, RoBERTa). No prompted LLMs.
- **Numbers:** Random Forest 99.59% accuracy (balanced), DistilBERT 98.35%. Transformers made about half as many errors as classical models (263 vs 550 on average).
- **Adversarial tests:** none.
- **Weaknesses:** source sizes in the appendix do not match the text; no check for formatting artefacts between corpora (our data cleaning found that Enron-Spam is lowercased and pre-tokenized while Nazario is raw HTML, which can make classification look easier than it is).
- **For us:** baseline for RQ1. Near-perfect clean accuracy is the starting point; our question is what happens after attacks. Their DistilBERT settings (256 tokens, LR 2e-5, 3 epochs) are a reasonable default for ours.

## [4] Afane et al., 2024

K. Afane, W. Wei, Y. Mao, J. Farooq and J. Chen, "Next-Generation Phishing: How LLM Agents Empower Cyber Attackers," arXiv:2411.13874, Nov. 2024. (Cited by [5] as IEEE BigData 2024; not yet checked.)

- **Data:** 1,200 Nazario emails (600/600) and 800 Nigerian Fraud emails.
- **Detectors:** Gmail, SpamAssassin, Proofpoint; Naive Bayes, SVM, Logistic Regression (TF-IDF); GPT-4, GPT-3.5, Claude 3 Sonnet, Llama 3, Gemini.
- **Attack:** GPT-4o rewrites phishing emails, zero-shot and few-shot, told to avoid urgency words and deadlines.
- **Numbers (Nazario, accuracy original -> few-shot rewrite):** Gmail 96.83% -> 88.00%, SpamAssassin 95.83% -> 86.50%, Naive Bayes 93.80% -> 81.42%, SVM 91.42% -> 80.25%. LLMs dropped less: GPT-4 99.12% -> 94.88% (Nigerian Fraud). Retraining classical models on LLM-rewritten emails raised SVM to 94.40%.
- **Weaknesses:** table counts do not match the stated class sizes; some text claims contradict the tables; the LLM detector prompt is not given; English only.
- **For us:** strongest evidence for RQ2 (paraphrasing). Prediction to test: classical models lose more than LLMs under paraphrasing. They list "other languages" as future work, which is exactly our extension.

## [5] Thapa et al., 2025

J. Thapa, G. Chahal, S. V. Gabreanu and Y. Otoum, "Phishing Detection in the Gen-AI Era: Quantized LLMs vs Classical Models," arXiv:2507.07406, Jul. 2025. (arXiv lists DOI 10.1109/SNPD65828.2025.11253009; not yet checked.)

- **Data:** 83,446 emails from TREC 2007 and Enron-Spam. Note: the labels are **spam vs legitimate**, not phishing.
- **Detectors:** LR, NB, RF, SVM (TF-IDF); CNN+LSTM/GRU models; quantized local LLMs run on an Apple M4 Max (Qwen 2.5 7B/14B/32B, DeepSeek-R1-Distill-Qwen 7B/14B), no fine-tuning.
- **Numbers:** Random Forest 98.01% accuracy, Bi-GRU 98.77%. LLMs much worse: Qwen 2.5 7B Q4 only 49%, Qwen 2.5 32B 81%, DeepSeek-R1 14B 79%. LLMs were thousands of times slower.
- **Adversarial tests:** none of their own; the paraphrasing numbers they show come from [4].
- **For us:** a warning for our LLM choice. Qwen 2.5 7B, which we planned to use, did no better than chance in their setup. We should test the prompt on a small sample first and report invalid outputs, as they did.

---

## What part 1 already shows (draft "gap")

- Only [1] tests all three attacks, and only on commercial LLMs with tiny multilingual sets.
- [3] and [5] compare classical ML with transformers or LLMs, but on clean data only.
- [4] tests paraphrasing on classical ML and LLMs, but not fine-tuned transformers, and only in English.
- No paper tests all three detector types on the same data under the same attacks, and none uses a low-resource language such as Kyrgyz.

## Corrections needed in D2

- Reference [1]: update the title to the current arXiv title (see above).
- The D2 sentence "Studies from 2025 show that all three weaken LLM detection [1], [2]" is wrong for [2], which studies websites and has no attacks. It should cite [1] only. Also, in [1] translation mainly raised false positives rather than lowering recall.
