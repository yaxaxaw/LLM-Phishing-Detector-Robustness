# Robustness of LLM-based phishing email detectors

Information Security mini research project (Project 2), group COMCEH-24.
Team: Azimbai Zhoodarov, Emirkhan Kaldarbekov.

We compare a classical baseline (TF-IDF + logistic regression), a fine-tuned DistilBERT and prompted LLMs on the same phishing email dataset, then measure how much paraphrasing, translation (Russian, Kyrgyz) and prompt injection reduce their recall. Details: [D1_Topic.md](deliverables/D1_Topic.md), [D2_Proposal.md](deliverables/D2_Proposal.md).

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
bash scripts/download_data.sh  # ~245 MB into data/raw/, verified by SHA-256
.venv/bin/python src/prepare_data.py
```

## Data

| Source | Used for | Emails (raw) |
|---|---|---|
| [Nazario phishing corpus](https://monkey.org/~jose/phishing/), CC BY 4.0 | phishing | 8,468 |
| [Enron-Spam](https://huggingface.co/datasets/SetFit/enron_spam), ham only | legitimate | 16,545 |
| [Phishing Email dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset) (Kaggle copy) | both | 18,650 |

`prepare_data.py` keeps subject and body, removes artefacts that reveal the label (HTML markup, spam-filter tags, corpus owner names, Enron-Spam's pre-tokenized format), replaces URLs and email addresses with `<URL>` / `<EMAIL>`, removes duplicates and balances the classes (seed 42):

- `data/interim/clean.csv`: 34,266 emails (12,664 phishing, 21,602 legitimate)
- `data/interim/balanced.csv`: 25,328 emails, 50/50
- `data/processed/train.csv` / `val.csv` / `test.csv`: 17,729 / 3,801 / 3,798 emails (70/15/15), split inside each label and source so every part keeps the 50/50 balance and the same source mix
- `data/processed/test_llm.csv`: 1,000 test emails (500 per class) for the slower LLM runs

The data files are not stored in this repository; `download_data.sh` fetches the exact versions.

## Repository layout

| Path | Contents |
|---|---|
| `deliverables/` | course deliverables: D1 topic, D2 proposal, D3 literature review |
| `notes/` | literature notes and the D3 source with citation keys like `[@hasan]` |
| `src/` | all code: data prep, baselines, DistilBERT, metrics, results summary, `build_d3.py` |
| `scripts/` | `download_data.sh` and `data_checksums.sha256` |
| `results/` | per-run JSON results and `summary.csv` |

Run every script from the repository root, e.g. `.venv/bin/python src/prepare_data.py`.
