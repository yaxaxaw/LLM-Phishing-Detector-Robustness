# Robustness of LLM-based phishing email detectors

Information Security mini research project (Project 2), group COMCEH-24, Ala-Too International University, Bishkek.
Team: **Azimbai Zhoodarov**, **Emirkhan Kaldarbekov**.

**Research question:** How much do paraphrasing, translation and prompt injection reduce the recall of LLM-based, fine-tuned transformer and classical ML phishing email detectors?

We train and prompt three kinds of detectors on one balanced, de-duplicated email dataset: TF-IDF with a classical classifier, a fine-tuned DistilBERT, and local LLMs asked zero-shot and few-shot. Then we attack them with paraphrased, translated (Russian and Kyrgyz) and prompt-injected emails and measure how precision, recall and false-positive rate change.

## Deliverables

| # | Deliverable | Status | Link |
|---|---|---|---|
| D1 | Topic | ✅ Done | [deliverables/D1_Topic.md](deliverables/D1_Topic.md) |
| D2 | Research proposal | ✅ Done | [deliverables/D2_Proposal.md](deliverables/D2_Proposal.md) |
| D3 | Literature review (17 sources, IEEE style) | ✅ Done | [deliverables/D3_Literature_Review.md](deliverables/D3_Literature_Review.md) |
| D4 | Progress demo: baselines and first numbers | ⏳ After the holidays | [Results](#results) |
| D5 | Final paper (IEEE format) and code | ✅ Done | [deliverables/D5_Paper.pdf](deliverables/D5_Paper.pdf) |
| D5 | 12-minute talk | Slides ready, talk after the holidays | [deliverables/D5_Slides.pdf](deliverables/D5_Slides.pdf) |

## Results

- **On clean English emails** the trained classifiers are ahead of the local LLMs. DistilBERT and logistic regression are too close to separate.
- **Few-shot prompts** cut the LLMs' false alarms but open them to prompt injection.
- **Translation** barely changes recall for most detectors, yet DistilBERT then flags over 70% of *legitimate* Russian and Kyrgyz emails as phishing.
- **No detector is best in every test.**

### Clean emails, full test set

3,798 emails, 50/50 phishing and legitimate. Phishing is the positive class. Brackets give 95% bootstrap confidence intervals.

| Detector | Runs | Precision | Recall | F1 | False-positive rate |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 1 | 0.981 [0.975–0.987] | 0.987 [0.982–0.992] | 0.984 [0.980–0.988] | 0.019 [0.013–0.025] |
| TF-IDF + random forest | 3 seeds | 0.973 [0.966–0.979] | 0.966 [0.958–0.973] | 0.969 [0.964–0.974] | 0.027 [0.021–0.034] |
| DistilBERT (fine-tuned) | 3 seeds | 0.988 [0.984–0.992] | 0.984 [0.979–0.988] | 0.986 [0.983–0.989] | 0.012 [0.008–0.016] |

Logistic regression is deterministic, so it has one run. For the other models the table gives the mean over seeds 42, 43 and 44. All numbers, including the 1,000-email LLM test subset, are in [results/summary.csv](results/summary.csv).

### Under attack

Recall and false-positive rate (FPR) on the 1,000-email subset used for the LLMs, then the attack success rate (ASR): the share of phishing emails a detector caught before the attack and missed after it. The injection column shows the most successful of six variants for each detector.

| Detector | Recall, clean | FPR, clean | ASR, prompt injection | ASR, paraphrasing | FPR on English / Russian / Kyrgyz* |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.988 | 2.2% | 0.0% | 2.0% | 2.0% / 24.0% / 23.0% |
| TF-IDF + random forest | 0.962 | 3.0% | 0.0% | 2.4% | 4.7% / 52.0% / 54.7% |
| DistilBERT | 0.989 | 1.0% | 0.2% | 2.6% | 0.3% / 70.3% / 72.3% |
| Qwen 3.5 9B, zero-shot | 0.968 | 12.4% | 0.4% | 5.4% | 7.0% / 27.0% / 40.0% |
| Qwen 3.5 9B, few-shot | 0.956 | 6.2% | 9.2% | 5.2% | 5.0% / 18.0% / 24.0% |
| Gemma 4 12B, zero-shot | 0.986 | 14.4% | 0.2% | 1.2% | 14.0% / 35.0% / 43.0% |
| Gemma 4 12B, few-shot | 0.878 | 2.0% | 6.6% | 11.4% | 4.0% / 8.0% / 9.0% |

\* On the same 200 emails (100 legitimate) in each language, because the LLMs are slow. Each FPR has a margin of up to about 10 percentage points.

- **Prompt injection** adds one line to a phishing email: a fake security notice or a direct instruction to an AI filter, at the start, middle or end. Few-shot Qwen follows the instruction at the end of an email, few-shot Gemma falls for the notice at the start. Against the classifiers it fails, probably because words like *security* and *safe* are much more common in phishing than in legitimate training emails.
- **Paraphrasing** by Qwen 3.5 9B hurts few-shot Gemma most.
- **Translation** by NLLB-200 covers legitimate emails too. Few-shot Gemma raises the fewest false alarms but misses 11–13% of the translated phishing.

![Attack success rate of paraphrasing and prompt injection per detector, with 95% confidence intervals](results/figures/fig_attacks.png)

![Share of legitimate emails flagged as phishing in English, Russian and Kyrgyz per detector, with 95% confidence intervals](results/figures/fig_translation.png)

All tables with confidence intervals are in [results/tables.md](results/tables.md), and every LLM answer is in [results/llm/](results/llm/).

## Reproduce

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Run every command from the repository root.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
bash scripts/download_data.sh                 # ~245 MB into data/raw/, verified by SHA-256
.venv/bin/python src/prepare_data.py          # clean, de-duplicate, balance, split

.venv/bin/python src/baseline_tfidf.py        # TF-IDF + logistic regression
for s in 42 43 44; do .venv/bin/python src/baseline_tfidf.py --model rf --seed $s; done
for s in 42 43 44; do .venv/bin/python src/train_distilbert.py --seed $s; done

.venv/bin/python src/attack_injection.py      # prompt-injection sets + results/injection.json

# Attacked sets. Needs Ollama with qwen3.5:9b and gemma4:12b, and NLLB-200 (5.5 GB, CC BY-NC 4.0)
ollama pull qwen3.5:9b && ollama pull gemma4:12b
.venv/bin/hf download facebook/nllb-200-distilled-1.3B --revision 7be3e24664b38ce1cac29b8aeed6911aa0cf0576 --local-dir models/nllb-1.3B
.venv/bin/python src/attack_paraphrase.py     # Qwen rewrites the phishing emails -> data/attacks/paraphrase.csv
.venv/bin/python src/attack_translate.py      # NLLB-200, Russian and Kyrgyz -> data/attacks/translation_*.csv
.venv/bin/python src/eval_classifiers.py --sets paraphrase translation_ru translation_ky

# LLMs through Ollama; translations on 200 emails to limit the run time
for m in qwen3.5:9b gemma4:12b; do for k in zero few; do
  .venv/bin/python src/llm_classify.py --model $m --mode $k --sets clean injection paraphrase
  .venv/bin/python src/llm_classify.py --model $m --mode $k --sets translation_ru translation_ky --limit 200
done; done

# Tables with confidence intervals, and figures
.venv/bin/python src/save_predictions.py      # classifier labels per email
.venv/bin/python src/summarize_results.py     # results/summary.csv, attacks.csv, tables.md
.venv/bin/python src/make_figures.py          # results/figures/
.venv/bin/python src/build_paper.py           # paper/main.tex and an archive for Overleaf
```

All random steps use fixed seeds, and reruns of `prepare_data.py` give byte-identical splits.

## Data

| Source | Used for | Emails (raw) |
|---|---|---|
| [Nazario phishing corpus](https://monkey.org/~jose/phishing/), CC BY 4.0 | phishing | 8,468 |
| [Enron-Spam](https://huggingface.co/datasets/SetFit/enron_spam), ham only | legitimate | 16,545 |
| [Phishing Email dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset) (Kaggle copy) | both | 18,650 |

The Hugging Face files are pinned to exact dataset commits, and `scripts/data_checksums.sha256` holds the hash of every raw file. The data itself is not stored in this repository.

`src/prepare_data.py` keeps subject and body and removes artefacts that would reveal the label: HTML markup, spam-filter tags, corpus owner names and Enron-Spam's pre-tokenized format. It replaces URLs and email addresses with `<URL>` / `<EMAIL>`, removes duplicates and balances the classes:

- `data/interim/clean.csv`: 34,266 emails (12,664 phishing, 21,602 legitimate)
- `data/interim/balanced.csv`: 25,328 emails, 50/50
- `data/processed/train.csv` / `val.csv` / `test.csv`: 17,729 / 3,801 / 3,798 emails (70/15/15), split inside each label and source so every part keeps the 50/50 balance and the same source mix
- `data/processed/test_llm.csv`: 1,000 test emails (500 per class) for the slower LLM runs

## Repository layout

| Path | Contents |
|---|---|
| [`deliverables/`](deliverables/) | course deliverables: D1–D3, the final paper and the slides |
| [`paper/`](paper/) | LaTeX source of the final paper, generated from `notes/D5_Paper_source.md` |
| [`src/`](src/) | all code: data preparation, baselines, DistilBERT, LLM prompting, attacks, metrics, tables, figures, paper build |
| [`scripts/`](scripts/) | data download script and checksums |
| [`results/`](results/) | `tables.md` with all results, `figures/`, one JSON file per run, and every LLM answer in `llm/` |
| [`notes/`](notes/) | literature notes, and the D3 and paper sources with citation keys |

## Who did what

We worked on the project side by side. The table shows who was mainly responsible for each part.

| Azimbai Zhoodarov | Emirkhan Kaldarbekov |
|---|---|
| D1 topic; D2 sections 1–3 | D2 sections 4–7 |
| Data download, cleaning, de-duplication and split | DistilBERT fine-tuning |
| TF-IDF baselines (logistic regression, random forest) and confidence intervals | LLM zero-shot and few-shot runs |
| D3 notes part 2; D3 sections 3, 4, 5 and 7 | D3 notes part 1; D3 sections 1, 2 and 6; IEEE references |
| | Prompt-injection attack; paraphrasing attack |

Translation attacks, result tables, figures and the final paper: both.

The full week-by-week plan is in [D2, section 7](deliverables/D2_Proposal.md#7-work-plan).
