# LSTM-based Question Answering System

A BiLSTM-based QA system for news articles that retrieves relevant passages and extracts short answers.

## Quick Start

### 1. Scraping

Scrape AI-related articles from HackerNoon:

```bash
python3 scripts/scrape_hackernoon_batch.py
```

Output: `data/raw/hackernoon_articles.jsonl`

### 2. Cleaning

Clean the scraped articles:

```bash
python3 scripts/clean_articles.py
```

Or specify custom input/output:

```bash
python3 scripts/clean_articles.py --input data/raw/hackernoon_articles.jsonl --output data/raw/hackernoon_articles_cleaned.jsonl
```

Output: `data/raw/hackernoon_articles_cleaned.jsonl`

### 3. Training

Train the BiLSTM QA model:

```bash
python3 scripts/train_bilstm_qa_tf.py
```

Or specify custom options:

```bash
python3 scripts/train_bilstm_qa_tf.py --data data/raw/hackernoon_articles_cleaned.jsonl --epochs 50 --output-dir models/bilstm_qa
```

Output: `models/bilstm_qa/best_model.h5` and `models/bilstm_qa/vocab.json`

### 4. Output (Inference)

Ask questions and get answers:

```bash
python3 scripts/inference_qa.py --question "What is AI?"
```

Or specify custom model/data:

```bash
python3 scripts/inference_qa.py \
  --question "What is machine learning?" \
  --model models/bilstm_qa/best_model.h5 \
  --vocab models/bilstm_qa/vocab.json \
  --data data/raw/hackernoon_articles_cleaned.jsonl \
  --max-passages 5
```

## Requirements

Install dependencies using uv:

```bash
uv sync
```

## Project Structure

```
.
├── data/
│   └── raw/              # Scraped and cleaned articles
├── models/
│   └── bilstm_qa/        # Trained models and vocab
├── scripts/              # Execution scripts
└── src/                  # Source code
    ├── data/            # Data processing
    └── models/          # Model definitions
```
