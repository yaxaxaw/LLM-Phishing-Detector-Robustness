# D3 - Literature Review

**Project 2: Robustness of LLM-based phishing email detectors**
Azimbai Zhoodarov, Emirkhan Kaldarbekov - Group COMCEH-24 - Information Security

<!-- OUTLINE. Each section is written separately and replaces its placeholder.
     Target length: 4-6 pages (about 2,200-2,800 words without the table and references).
     Rubric: compare approaches critically, not one summary per paper; clear gap; mostly 2024-2026. -->

## 1. Introduction and scope
<!-- Citation keys like [@apwg] are replaced by IEEE numbers [1], [2], ... in the final step. -->

The Anti-Phishing Working Group observed 853,244 phishing attacks in the fourth quarter of 2025 and about 3.8 million over the whole year. Wire-transfer business email compromise attacks in that quarter were 136% higher than in the third quarter [@apwg].

Most research on automatic detection looks at web pages and URLs rather than at the email itself. Of 105 machine-learning studies published between 2017 and 2024, 61 addressed phishing websites and 23 addressed email [@wilk]. An earlier review of deep-learning detectors found URL data to be the most common input [@catal], and Wood et al. made the same observation when arguing for detection before the user clicks [@wood]. Detection from the text of the email is a smaller line of work. It has drawn more attention since large language models (LLMs) became able to read an email much as a person does, and recent studies report accuracies above 90% for such detectors [@hasan], [@kyaw].

This review covers detectors that classify the subject and body of an email: classical machine learning on TF-IDF features, fine-tuned small transformers such as DistilBERT, and prompted LLMs. We ask two questions of the literature: how these three families compare on clean data, and how well they resist three attacks that an attacker with access to an LLM can run at almost no cost, namely paraphrasing, translation and prompt injection. URL, header and attachment analysis are outside our scope and appear only for contrast.

Sources were collected from the three references given for the project, from searches on arXiv and publisher sites (MDPI, IEEE Xplore, Elsevier, Springer) with terms such as "LLM phishing email detection", "adversarial phishing email" and "prompt injection phishing", and from a list of phishing-detection papers the team had compiled earlier. We gave priority to work from 2024-2026; all eleven core sources fall in that period, and older reviews are used only as background. Several core sources are arXiv preprints that have not yet been peer reviewed, which we point out where it matters.

## 2. Detectors on clean data: classical ML, transformers and LLMs
<!-- Lead: Emirkhan. ~600 words.
     Classical TF-IDF models reach 94-99% [3], [5], [10]; fine-tuned transformers similar or slightly better, fewer errors [3]; prompted LLMs: commercial strong (95%) [1], local quantized weak (49-81%) [5]; LLMs catch more phishing but raise more false alarms than specialised models [2].
     Critical points: numbers not comparable across studies (different data) [10]; leakage and artefacts between corpora [our cleaning, background review]; few repeated runs or CIs. -->

## 3. Robustness to LLM rewriting and word-level perturbations
<!-- Lead: Azimbai. ~500 words.
     LLM paraphrasing: classical models lose ~11-13 points, LLM detectors ~4 [4]; commercial LLMs mostly resist rewrites (ASR 0-12.7%) [1].
     Character/word edits: LR drops to 2.41% under open-box DeepWordBug [8]; transformers also vulnerable [9].
     Defences: preprocessing [8], adversarial fine-tuning [4], [9].
     Critical points: perturbation attacks are white-box and unnatural; LLM rewriting is the realistic threat but tested only on small sets and never on fine-tuned transformers. -->

## 4. Robustness to translation and multilingual input
<!-- Lead: Azimbai. ~300 words.
     [1]: translation mostly raises false positives on legitimate emails (Claude 2.4% -> 24.1%), only 9 phishing emails per language.
     [4] names other languages as future work; [8] translates everything to English as preprocessing; multilingual text as an injection trick [7].
     Critical point: no study uses a low-resource language or measures both recall and FPR on translated data. -->

## 5. Prompt injection against LLM-based detectors
<!-- Lead: Azimbai. ~400 words.
     Email classifier: low ASR with fixed bracketed templates on commercial LLMs [1].
     Website detectors: pretexting, 39.9-84.7% ASR, open models worst; InjectDefuser helps GPT-5 but not Llama 4 [6].
     Email assistants: large adaptive challenge, spotlighting and detectors help but do not solve it [7].
     Critical point: no test of a "this email is safe" injection against classical, transformer and LLM email classifiers side by side; classical models should be immune by design - untested. -->

## 6. Comparison of prior approaches
<!-- Both. Table from the notes + ~200 words reading the table. -->

## 7. Research gap and how our project addresses it
<!-- Both. ~250 words. Map each gap to our RQ1-RQ3 and design choices (one dataset, three detector types, three attacks, Kyrgyz + Russian, legitimate emails translated, repeated runs and CIs). -->

## References
<!-- IEEE style, [1]-[11] core + background sources, in order of first citation. -->
