# Reproduction Guide

## Prerequisites
- Python 3.10+
- PyTorch 2.2+
- LightGBM 4.0+
- 8GB+ RAM, optional GPU (CUDA 11+)
- IEEE-CIS dataset from Kaggle (https://www.kaggle.com/c/ieee-fraud-detection)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,baselines,temporal]"

# Download IEEE-CIS data from Kaggle into data/raw/ieee_cis/
# Files: train_transaction.csv, train_identity.csv