# D3 working notes, part 2 (Azimbai Zhoodarov)

Second half of the literature review: Azimbai's 10 internship sources sorted by fit, plus 4 new sources on prompt injection and adversarial robustness. Numbers marked "verified" were checked against the paper's own text and tables.

Numbering continues from part 1 ([1]-[5]).

---

## A. Core sources (go into the review and the comparison table)

### [6] Koide, Nakano and Chiba, 2026: prompt injection against LLM phishing detectors

T. Koide, H. Nakano and D. Chiba, "Clouding the Mirror: Stealthy Prompt Injection Attacks Targeting LLM-based Phishing Detection," arXiv:2602.05484, 2026 (accepted at RAID 2026).

- **Target:** LLM detectors of phishing **websites** (URL, HTML, screenshot), not emails.
- **Attacks:** 5 techniques, the strongest being "legitimate pretexting" (telling the model the page is, e.g., a university training site); also role hijacking and output-format hijacking. Instructions hidden in HTML comments, metadata, invisible or tiny text, images, URL parts.
- **Models:** GPT-5, Grok 4 Fast, Llama 4 Maverick, Gemma 3 27B.
- **Numbers (verified, Table 2, 2,000 injected pages):** attack success rate without defence 39.9% (GPT-5), 65.1% (Grok 4 Fast), 84.7% (Llama 4 Maverick), 64.7% (Gemma 3 27B). Their defence InjectDefuser (trust-boundary delimiters, telling the model to ignore in-page instructions, output validation) lowered it to 0.3% / 26.1% / 61.7% / 36.7%. On 225 injected real phishing pages (Table 5): 52.0%-77.8% without defence.
- **Note:** refusals and malformed outputs count as a successful attack. The defence raised Gemma 3's false-positive rate on benign sites from 6.5% to 25.2% (Table 6), although the abstract calls the FPR "low".
- **For us:** pretexting is the website version of our "this email is safe" injection. Open models were much easier to fool than GPT-5, and we use open models. Their delimiter defence is the same idea as the spotlighting extension we considered.

### [7] Abdelnabi et al., 2025: LLMail-Inject

S. Abdelnabi et al., "LLMail-Inject: A Dataset from a Realistic Adaptive Prompt Injection Challenge," arXiv:2506.09956, 2025 (EMNLP 2026 Findings).

- **Target:** an LLM **email assistant** that summarises emails and can send email; attackers send one email with injected instructions.
- **Data:** public challenge, 370,724 + 90,916 attack submissions from 292 + 110 teams; 208,095 unique prompts, released on Hugging Face.
- **Defences:** spotlighting (marking untrusted text with delimiters), Prompt Shield classifier, LLM judge, TaskTracker. Only 0.8% of phase-1 submissions succeeded end to end; stacking all defences cut team success on the hardest level to 0.166.
- **For us:** the closest email setting to our injection attack. Different goal (trigger a tool call, not flip a phishing label), but it shows that injected text in an email body reaches the model and that delimiter-style defences help without solving the problem.

### [8] Kulal et al., 2025: character-level attacks on classical email detectors

D. H. Kulal, C. P. Arannonu, A. Anwar, N. Rastogi and Q. Niyaz, "Robust ML-based Detection of Conventional, LLM-Generated, and Adversarial Phishing Emails Using Advanced Text Preprocessing," arXiv:2510.11915, 2025.

- **Data:** Millersmiles and Nazario phishing, Enron legitimate (same corpora as ours, plus Millersmiles); a later 2015-2024 set for "deployment" testing.
- **Detectors:** LR, SVM, RF, KNN, MLP on TF-IDF, Word2Vec and GloVe.
- **Attacks:** TextAttack character-level edits (DeepWordBug, Pruthi, TextBugger, homoglyphs). No paraphrasing, translation or prompt injection.
- **Numbers (verified, Tables 9-10, Word2Vec features):** the attack is "open-box" (full access to model parameters). DeepWordBug cut LR accuracy from 88.96% to 2.41% (attack success rate 97.29%). Their defence, spelling correction plus word splitting before classification, brought LR back to 94.19% (15.84% with basic preprocessing only). Attacks were run on about 10% of the 4,491 deployment phishing emails. Abstract: 94.26% accuracy, F1 84.39% in the deployment setting.
- **Interesting detail:** their preprocessing translates non-English emails to English first. That is a ready-made defence against our translation attack, worth one line in our Discussion.
- **For us:** shows TF-IDF + LR is very fragile to small edits; our attacks (paraphrase, translation) change meaning-preserving wording rather than characters.

### [9] Chen et al., 2024/2025: PEEK

F. Chen, T. Wu, V. Nguyen, S. Wang, A. Abuadbba and C. Rudolph, "PEEK: Phishing Evolution Framework for Phishing Generation and Evolving Pattern Analysis using Large Language Models," arXiv:2411.11389, 2024 (rev. 2025).

- **Data:** about 70,000 phishing emails from IWSPA-AP, Nazario, Miller Smiles, Phish Bowl, Nigerian Fraud and a private set; 13,800 after filtering. Benign mostly Enron.
- **Method:** fine-tuned Llama 3.1 8B generates new phishing; detectors are then fine-tuned on it. Two detector groups: **D1 = phishing vs benign** (RoBERTa, ALBERT, SQ) and **D2 = human-written vs LLM-generated phishing** (DistilBERT, RoBERTa-Syn, T5-Encoder). So their DistilBERT is *not* a phishing-vs-benign detector like ours.
- **Attacks:** TextFooler, PWWS, Pruthi, DeepWordBug (word/character perturbations).
- **Numbers (verified, Tables III and XII):** RoBERTa (phishing vs benign) under TextFooler: accuracy under attack 0.30 before and 0.72 after fine-tuning on PEEK emails; attack success rate 44.44% -> 19.6%. Under DeepWordBug: 14.81% -> 8.76%. Abstract: adversarial sensitivity reduced by up to 70%.
- **For us:** shows that fine-tuned transformer detectors are also vulnerable to word-level attacks and that adversarial fine-tuning helps. Does not test LLM detectors, paraphrasing, translation or injection.

### [10] Kyaw, Gutierrez and Ghobakhlou, 2024: review of deep learning for phishing email

P. H. Kyaw, J. Gutierrez and A. Ghobakhlou, "A Systematic Review of Deep Learning Techniques for Phishing Email Detection," *Electronics*, vol. 13, no. 19, art. 3823, 2024, doi: 10.3390/electronics13193823.

- PRISMA review of 33 studies (2019-2024), email-focused.
- Reported accuracies of 94.6% (TF-IDF + LR) to 98.89% (word-embedding DL) and 97.46% for a customised ChatGPT; it notes the numbers are not comparable because studies use different data.
- Mentions one robustness study (GPT-2/TextAttack adversarial emails against BERT models).
- **For us:** the best recent survey for the email channel. Its point about incomparable datasets is exactly our motivation for testing all detectors on one dataset.

### [11] APWG, 2026: phishing statistics for the introduction

Anti-Phishing Working Group, "Phishing Activity Trends Report, 4th Quarter 2025," APWG, 2026. [Online]. Available: https://docs.apwg.org/reports/apwg_trends_report_q4_2025.pdf

- 853,244 phishing attacks observed in Q4 2025, down 4% from 892,494 in Q3. About 3.8 million attacks in 2025, up slightly from 3.76 million in 2024.
- 866 brands targeted in Q4 2025. Business email compromise wire-transfer attacks rose 136% from Q3 (report pp. 11-12).
- **For us:** one or two numbers for the first paragraph of the Introduction.

---

## B. Mention only (background, one sentence each)

| Source | What it is | Why only background |
|---|---|---|
| T. Wood, V. Basto-Fernandes, E. Boiten and I. Yevseyeva, "Systematic Literature Review: Anti-Phishing Defences and Their Application to Before-the-click Phishing Email Detection," arXiv:2204.13054, 2022 | review of 21 primary studies; argues most work targets websites, not emails | before LLMs, no attacks |
| C. Catal, G. Giray, B. Tekinerdogan, S. Kumar and S. Shukla, "Applications of deep learning for phishing detection: a systematic literature review," *Knowl. Inf. Syst.*, vol. 64, no. 6, pp. 1457-1500, 2022 | review of 43 journal articles; URL data was the most used source | mostly URLs, before LLMs |
| J. L. Wilk-Jakubowski, L. Pawlik, G. Wilk-Jakubowski and A. Sikora, "Machine Learning and Neural Networks for Phishing Detection: A Systematic Review (2017-2024)," *Electronics*, vol. 14, no. 18, art. 3744, 2025 | review of 105 studies (2017-2024): 61 on websites, 23 on email (verified, Sec. 4.3); names train/test overlap and temporal leakage from random splits as the most common validity threats (Sec. 4.6) | no own experiments |
| S. Asiri, Y. Xiao, S. Alzahrani, S. Li and T. Li, "A Survey of Intelligent Detection Designs of HTML URL Phishing Attacks," *IEEE Access*, vol. 11, pp. 6421-6443, 2023 | survey of URL/HTML detectors | URLs; full text not read (publisher page did not load) |
| O. K. Sahingoz, E. Buber, O. Demir and B. Diri, "Machine learning based phishing detection from URLs," *Expert Syst. Appl.*, vol. 117, pp. 345-357, 2019 | classic URL-based ML detector | URLs; full text not read (publisher page did not load) |
| N. F. Almujahid, M. A. Haq and M. Alshehri, "Comparative evaluation of machine learning algorithms for phishing site detection," *PeerJ Comput. Sci.*, vol. 10, e2131, 2024 | 8 classifiers on two website-feature datasets | websites, no attacks |

These six support one paragraph: "most phishing-detection research uses URL or website features [..]; email-text detection is a smaller line of work [..]".

## C. Do not use

| Source | Reason |
|---|---|
| Y. Tian et al., "From Past to Present: A Survey of Malicious URL Detection Techniques, Datasets and Code Repositories," arXiv:2504.16449, 2025 | URL survey, preprint under review; adds nothing beyond the URL sources above |
| PhiUSIIL Phishing URL dataset, UCI ML Repository, dataset 967 (Prasad and Chandra, 2024) | 235,795 URLs with 54 URL/page features, no email text; cannot be used with our detectors or attacks |

---

## Count against the D3 requirements

- Core sources: [1]-[11] = 11 (requirement: at least 10).
- From 2024-2026: [1], [2], [3], [4], [5], [6], [7], [8], [9], [10], [11] = 11 (requirement: at least 6).
- Plus 6 background sources, so the reference list will have about 17 entries.

## Draft comparison table for D3

| Work | Channel | Detectors | Paraphrase | Translation | Prompt injection | Same data for all detectors |
|---|---|---|---|---|---|---|
| [1] Hasan 2025 | email | commercial LLMs | yes | yes (3 languages) | yes | LLMs only |
| [3] Tarapiah 2025 | email + URL | classical ML, small transformers | no | no | no | yes |
| [4] Afane 2024 | email | filters, classical ML, LLMs | yes | no | no | partly |
| [5] Thapa 2025 | email (spam) | classical, DL, local LLMs | no | no | no | yes |
| [6] Koide 2026 | website | LLMs | no | no | yes | LLMs only |
| [7] Abdelnabi 2025 | email assistant | LLMs + injection detectors | no | partly (multilingual attacks) | yes | n/a |
| [8] Kulal 2025 | email | classical ML | no (char-level edits) | no | no | yes |
| [9] Chen 2024 | email | transformers (RoBERTa etc.) | no (word-level edits) | no | no | yes |
| **Ours** | email | TF-IDF, DistilBERT, local LLMs | yes | yes (Russian, Kyrgyz) | yes | **yes** |

## Updated gap

Part 1 found no work that tests all three detector types on the same data under the same attacks. Part 2 confirms it and adds two points:
- Prompt-injection work targets either website detectors [6] or email assistants [7]; nobody has tested a "this email is safe" injection against classical, transformer and LLM email classifiers side by side.
- Adversarial work on classical models and DistilBERT [8], [9] uses character- or word-level edits, not the meaning-preserving rewrites and translations an attacker with an LLM would actually use.
