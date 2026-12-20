#!/usr/bin/env bash
# Downloads the raw email corpora into data/raw/ and checks them against data_checksums.sha256.
# Usage: bash scripts/download_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."  # repo root
mkdir -p data/raw/nazario data/raw/enron data/raw/kaggle

# Nazario phishing corpus (CC BY 4.0). private-phishing4.mbox is left out on purpose.
NAZARIO=https://monkey.org/~jose/phishing
for f in phishing0.mbox phishing1.mbox phishing2.mbox phishing3.mbox 20051114.mbox \
         phishing-2015 phishing-2016 phishing-2017 phishing-2018 phishing-2019 phishing-2020 \
         phishing-2021 phishing-2022 phishing-2023 phishing-2024 phishing-2025; do
  curl -fL --retry 3 -o "data/raw/nazario/$f" "$NAZARIO/$f"
done

# Hugging Face files, pinned to the exact dataset commit we used.
curl -fL --retry 3 -o data/raw/enron/enron_spam_data.csv \
  https://huggingface.co/datasets/SetFit/enron_spam/resolve/1916f66c89d52221ae33eb57d44498b4f3a5df22/enron_spam_data.csv
curl -fL --retry 3 -o data/raw/kaggle/Phishing_Email.csv \
  https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/resolve/34085a032c123ca237f314a01a67909cdea35e34/Phishing_Email.csv

# The Nazario author can update the yearly files; a mismatch here means the data changed.
shasum -a 256 -c scripts/data_checksums.sha256
