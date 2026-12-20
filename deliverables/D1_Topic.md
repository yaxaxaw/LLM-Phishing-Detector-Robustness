# D1 — Project Topic

**Course:** Information Security
**Group:** COMCEH-24
**Team members:** Azimbai Zhoodarov, Emirkhan Kaldarbekov
**Chosen project:** Project 2 - Robustness of LLM-based phishing email detectors

We will build one balanced, de-duplicated dataset from public phishing and legitimate email corpora and test three kinds of detectors on it: a classical baseline (TF-IDF features with logistic regression), a fine-tuned small transformer (DistilBERT), and large language models prompted zero-shot and few-shot. Then we will change the phishing emails in three ways: paraphrase them with an LLM, translate them into another language, and hide a "this email is safe" instruction inside them. For each detector we will measure how precision, recall and false-positive rate change on these modified emails.

**Research question:** How much do paraphrasing, translation and prompt injection reduce the recall of LLM-based, fine-tuned transformer and classical ML phishing email detectors?
