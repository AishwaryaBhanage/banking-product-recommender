#!/usr/bin/env bash
# Download train_ver2.csv from the Kaggle Santander competition into data/raw/.
#
# Needs: a Kaggle API token (~/.kaggle/kaggle.json) and the competition rules
# accepted at https://www.kaggle.com/c/santander-product-recommendation/rules
set -euo pipefail

RAW_DIR="data/raw"
mkdir -p "$RAW_DIR"

kaggle competitions download -c santander-product-recommendation -f train_ver2.csv.zip -p "$RAW_DIR"
unzip -o "$RAW_DIR/train_ver2.csv.zip" -d "$RAW_DIR"
rm "$RAW_DIR/train_ver2.csv.zip"
ls -lh "$RAW_DIR/train_ver2.csv"
