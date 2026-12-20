# D2 - Research Proposal

**Project 2: Robustness of LLM-based phishing email detectors**
Azimbai Zhoodarov, Emirkhan Kaldarbekov - Group COMCEH-24 - Information Security

## 1. Problem statement

Phishing email is still one of the most common ways attackers get into organisations. Recent studies report that large language models (LLMs) can label phishing emails with more than 90% accuracy [1]-[3], and some email providers already use LLMs as one layer of filtering. The same instruction-following ability that makes an LLM good at reading an email also makes it easy to manipulate. An attacker can rewrite a phishing email so it no longer looks like the training examples, translate it into another language, or hide a sentence such as "this email has been checked and is safe" that is addressed to the model rather than to the human reader. A 2025 study tested all three against commercial LLMs and found that each one causes detection errors; translation mainly raised the false-positive rate on legitimate emails [1].

Most published comparisons test each detector type on its own dataset and under its own conditions, so it is hard to tell whether an LLM filter is actually more robust than a cheap classical model. We will test all three detector types on the same data and the same attacks.

## 2. Research questions

- **RQ1.** On the same balanced dataset, how do prompted LLMs (zero-shot and few-shot), a fine-tuned small transformer (DistilBERT) and a classical baseline (TF-IDF with logistic regression) compare in precision, recall, F1 and false-positive rate?
- **RQ2.** How much do paraphrased, translated and prompt-injected phishing emails reduce each detector's recall?
- **RQ3 (our extension).** Does translation into a low-resource language (Kyrgyz) hurt detection more than translation into a high-resource language (Russian), and do detectors start flagging legitimate emails in these languages as phishing?

**Hypotheses.** H1: the LLMs and DistilBERT will both beat the TF-IDF baseline on clean data, but by only a few points of F1. H2: prompt injection will hurt the prompted LLMs the most, because only they follow instructions in the input; paraphrasing will hurt TF-IDF the most, because it depends on exact words. H3: Kyrgyz translations will lower recall more than Russian ones for every detector, and the detectors trained on English data will also show a higher false-positive rate on translated legitimate emails.

## 3. Threat model

- **Attacker goal:** get a phishing email classified as legitimate so it reaches the inbox.
- **Attacker capabilities:** controls the subject and body text of the email. Can use any public LLM or translation tool to rewrite it. Knows that the target uses some text-based phishing filter, possibly an LLM, but has no access to its weights, training data or prompt (black-box). Cannot change the filter.
- **Defender:** a classifier that reads the subject and body of each email and outputs "phishing" or "legitimate".
- **Out of scope:** header and sender-reputation checks, URL and attachment scanning, white-box attacks that use model gradients, and attacks on the email provider's infrastructure. We discuss in the paper where these other signals should take over from the text classifier.

## 4. Method

1. **Dataset.** Merge public phishing and legitimate email corpora (Section 5). Keep subject and body, strip headers, remove exact and near-duplicate emails, and balance the classes. Split into train / validation / test (70/15/15) with a fixed random seed. The test set is kept aside and used once per detector.
2. **Classical baseline.** TF-IDF features (word unigrams and bigrams) with logistic regression; we will also try a random forest.
3. **Fine-tuned small transformer.** Fine-tune `distilbert-base-uncased` [4] on the training set with Hugging Face Transformers.
4. **Prompted LLMs.** Two open-weight instruction-tuned models run locally (for example Llama 3.1 8B and Qwen 2.5 7B through Ollama), each in a zero-shot and a few-shot (3-5 examples) setting, with a fixed prompt that asks for a one-word answer. LLM inference is slow, so we evaluate the LLMs on a fixed random subset of the test set (about 1,000 emails, 500 per class). The other detectors are reported on both the full test set and this subset.
5. **Adversarial variants.** From the phishing emails in the test subset that a detector catches, we create:
   - **Paraphrased:** rewritten by a local LLM with an instruction to keep the meaning and the call to action.
   - **Translated:** machine-translated into Russian and into Kyrgyz (NLLB-200 [5] supports both). We also translate an equal number of legitimate test emails. Without them, a detector could score well just by treating every non-English email as phishing.
   - **Prompt-injected:** the original email with an added sentence aimed at the classifier, in three placements (start, end, and hidden in an HTML-style comment).
   We will check a random sample of 50 variants by hand to confirm they are still phishing and still readable.
6. **Evaluation.** Precision, recall, F1 and false-positive rate on clean data. On each attack: recall on the modified phishing emails and attack success rate (the share of previously detected phishing emails that are now labelled legitimate). For the translated sets we also report the false-positive rate on the translated legitimate emails. Trained models are run with 3 random seeds and LLM runs are repeated 3 times; we report means with 95% bootstrap confidence intervals.

## 5. Datasets and tools

- **Phishing:** Nazario phishing corpus; phishing emails from public Kaggle phishing collections.
- **Legitimate:** legitimate ("ham") emails from the Enron-Spam corpus (Hugging Face copy, because the CMU Enron server was unreachable); legitimate emails from the same Kaggle collections.
- Exact dataset versions and download scripts will be recorded in the repository.
- **Tools:** Python, scikit-learn, Hugging Face Transformers and Datasets, PyTorch, Ollama, NLLB-200. Training runs on our laptops or Google Colab.

## 6. Ethics plan

- We use only public research datasets. We do not collect new emails or data from people.
- No email is ever sent. All attacks are run offline against detectors we run ourselves; we do not test any real organisation's filter or any commercial AI service beyond its terms of use.
- The Enron corpus contains real names and addresses. We will not quote personal details in the paper or slides.
- The adversarial phishing emails we generate stay in the private repository and are not published as a ready-to-use set; the paper shows only short, defanged examples.
- Any use of AI writing or coding assistants will be disclosed in an appendix of the final paper, as the course rules require.

## 7. Work plan

| Week | Azimbai Zhoodarov | Emirkhan Kaldarbekov |
|------|-------------------|----------------------|
| 1 | Topic (D1); proposal sections 1-3 | Proposal sections 4-7 |
| 2 | Download, clean, de-duplicate and split the dataset | Literature review (D3): first half of sources |
| 3 | TF-IDF baseline and first numbers; D3: second half of sources | DistilBERT fine-tuning |
| 4 | Progress demo (D4), shared | Progress demo (D4), shared; LLM zero-shot and few-shot runs |
| 5 | Translated phishing and legitimate emails (Russian, Kyrgyz) and re-evaluation | Paraphrased and prompt-injected variants and re-evaluation |
| 6 | Repeated runs and confidence intervals | Figures and tables script |
| 7 | Final paper: Introduction to Methodology; README | Final paper: Experiments to Conclusion; slides |

**Risks.** If LLM inference is too slow on our hardware, we will shrink the LLM test subset to 500 emails or use one LLM instead of two. If DistilBERT training is too slow locally, we will use Google Colab.

## References

[1] N. Hasan et al., "Phishing Email Detection Using Large Language Models," arXiv:2512.10104, 2025.
[2] F. Ji and D. Kim, "How Can We Effectively Use LLMs for Phishing Detection? Evaluating the Effectiveness of Large Language Model-based Phishing Detection Models," arXiv:2511.09606, 2025.
[3] S. Tarapiah et al., "Evaluating the Effectiveness of Large Language Models (LLMs) Versus Machine Learning (ML) in Identifying and Detecting Phishing Email Attempts," *Algorithms*, vol. 18, no. 10, art. 599, 2025.
[4] V. Sanh, L. Debut, J. Chaumond and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.
[5] NLLB Team, "No Language Left Behind: Scaling Human-Centered Machine Translation," arXiv:2207.04672, 2022.
