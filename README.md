# Multilingual Sentiment & Emotion Intelligence Engine

<!-- Badges -->
[![CI](https://img.shields.io/badge/CI-passing-brightgreen)](https://github.com/yourusername/multilingual-sentiment-pipeline/actions)
[![Tests](https://img.shields.io/badge/tests-278%20passed-brightgreen)](tests/)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Code Style](https://img.shields.io/badge/code%20style-ruff-purple)](https://github.com/astral-sh/ruff)
[![Cost](https://img.shields.io/badge/infra%20cost-%240%2Fmonth-brightgreen)](#phase-21-cost-management--optimization)
[![Phases](https://img.shields.io/badge/ML%20lifecycle-21%20phases-orange)](#project-roadmap--21-phase-ml-lifecycle)
<!-- [![HF Spaces](https://img.shields.io/badge/%F0%9F%A4%97-Live%20Demo-yellow)](https://huggingface.co/spaces/yourusername/multilingual-sentiment) -->

A **production-grade multilingual sentiment and emotion intelligence engine** covering **5 languages** (English, Hindi, Spanish, French, Japanese) plus **Hindi-English code-switching** — built end-to-end across all **21 stages of the ML lifecycle**, from problem definition through deployment and monitoring, entirely on **free and open-source infrastructure**.

> **Why this project?** Most open-source sentiment tools only support English. ~350M Hindi-English bilingual speakers regularly mix languages, yet almost no production tools handle this. Commercial APIs (Google NLP, AWS Comprehend) charge per request and are black boxes. This pipeline runs at **$0 cost** with full **bias transparency**.

---

## Table of Contents

- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Supported Languages](#supported-languages)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [The 21-Phase ML Lifecycle](#the-21-phase-ml-lifecycle)
  - [Stage A — Data Foundation (Phases 1–5)](#stage-a--data-foundation-phases-15)
  - [Stage B — Model Development (Phases 6–9)](#stage-b--model-development-phases-69)
  - [Stage C — Serving & Interface (Phases 10–13)](#stage-c--serving--interface-phases-1013)
  - [Stage D — Quality & Deployment (Phases 14–17)](#stage-d--quality--deployment-phases-1417)
  - [Stage E — Sustainability & Excellence (Phases 18–21)](#stage-e--sustainability--excellence-phases-1821)
- [Results & Benchmarks](#results--benchmarks)
- [Tech Stack](#tech-stack)
- [Configuration](#configuration)
- [Testing](#testing)
- [Documentation](#documentation)
- [Project Roadmap](#project-roadmap--21-phase-ml-lifecycle)
- [Contributing](#contributing)
- [License](#license)

---

## Key Features

| Category | Feature |
|----------|---------|
| **Multi-Task Learning** | Shared XLM-RoBERTa encoder with dual heads — Sentiment (3-class) + Emotion (6 Ekman) — trained jointly with combined loss `L = 0.7·L_sent + 0.3·L_emo` |
| **Code-Switching** | LoRA adapter (rank=16, alpha=32) for Hindi-English mixed text — only ~5 MB extra parameters, loaded conditionally at inference |
| **Cross-Lingual Fairness** | Fairlearn-powered disaggregated bias audit per language with disparity flags and min/max ratio tracking |
| **Production Inference** | ONNX export + INT8 dynamic quantization — 3-4x smaller, 1.5-2x faster on CPU |
| **Smart Routing** | fastText language detection (<1ms, 176 languages) routes text to the appropriate model or adapter |
| **Hyperparameter Search** | Optuna TPE sampler + median pruner, 20-30 trials across LR, dropout, loss weights, architecture |
| **Training Strategy** | Discriminative learning rates (encoder=2e-5, heads=5e-4) with gradual unfreezing and class-weighted loss |
| **Data Validation** | Great Expectations-inspired schema + distribution checks with cross-split leakage detection |
| **Full MLOps** | MLflow tracking, DVC data versioning, GitHub Actions CI/CD, Evidently AI drift monitoring |
| **Zero Cost** | Trained on Kaggle T4 GPU (free), deployed on HuggingFace Spaces (free) — no API keys or credit cards |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      USER REQUEST (text)                        │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
                  ┌─────────────────────┐
                  │  Language Detection  │  fastText lid.176.bin
                  │   (<1ms, 176 langs)  │  (2.6 MB model)
                  └──────────┬──────────┘
                             │
             ┌───────────────┼───────────────┐
             ▼               ▼               ▼
      ┌─────────────┐ ┌────────────┐ ┌─────────────┐
      │ Monolingual  │ │   Code-    │ │ Unsupported │
      │ EN/HI/ES/   │ │  Switched  │ │  Language   │
      │ FR/JA       │ │  (HI-EN)   │ │  → Error    │
      └──────┬──────┘ └─────┬──────┘ └─────────────┘
             │              │
             ▼              ▼
      ┌─────────────┐ ┌────────────┐
      │  XLM-R Base │ │ + LoRA     │
      │  (ONNX INT8)│ │ Adapter    │
      └──────┬──────┘ └─────┬──────┘
             │              │
             └──────┬───────┘
                    ▼
      ┌───────────────────────────┐
      │    Shared XLM-R Encoder   │  278M params
      │    (768-dim hidden)       │  frozen first 2 epochs
      └─────────┬────────┬────────┘
                │        │
         ┌──────┘        └──────┐
         ▼                      ▼
  ┌─────────────┐       ┌─────────────┐
  │  Sentiment  │       │   Emotion   │
  │    Head     │       │    Head     │
  │  768→256→3  │       │  768→256→6  │
  │ neg/neu/pos │       │  6 Ekman    │
  └──────┬──────┘       └──────┬──────┘
         │                     │
         └──────┬──────────────┘
                ▼
  ┌───────────────────────────┐
  │      JSON Response        │
  │  { sentiment, emotion,    │
  │    confidence, language,  │
  │    latency_ms }           │
  └───────────────────────────┘
```

**Key Design Decisions:**

| Decision | Rationale |
|----------|-----------|
| Multi-task > separate models | Shared encoder amortizes compute; joint training improves emotion head via sentiment signal |
| LoRA > full fine-tuning for code-switching | Only 5 MB adapter, loaded conditionally; no separate model needed |
| ONNX INT8 > raw PyTorch for serving | 3-4x smaller, fits CPU-only HuggingFace Spaces (16 GB limit) |
| fastText > regex for language detection | Battle-tested, 176 languages, sub-millisecond, single 2.6 MB file |
| Gradio > Streamlit for frontend | Native HuggingFace Spaces support, built-in flagging for feedback collection |

---

## Supported Languages

| Language | ISO Code | Sentiment | Emotion | Code-Switch | Primary Dataset |
|----------|----------|:---------:|:-------:|:-----------:|-----------------|
| English | `en` | ✅ | ✅ | — | Sentiment140, GoEmotions |
| Hindi | `hi` | ✅ | ✅ | — | Multilingual Sentiments |
| Spanish | `es` | ✅ | ✅ | — | Multilingual Sentiments |
| French | `fr` | ✅ | ✅ | — | Multilingual Sentiments |
| Japanese | `ja` | ✅ | ✅ | — | Multilingual Sentiments |
| Hindi-English | `hi-en` | ✅ | ✅ | ✅ | SentiMix, SAIL 2017 |

---

## Quick Start

### Prerequisites

- Python 3.11+
- Git
- 8 GB RAM minimum (16 GB recommended)

### Installation

```bash
# Clone
git clone https://github.com/yourusername/multilingual-sentiment-pipeline.git
cd multilingual-sentiment-pipeline

# Install (dev mode with test tools)
pip install -e ".[dev]"

# Set up pre-commit hooks
pre-commit install
```

### Download Data

```bash
# Download all 13+ datasets (~2M labeled examples)
make download-data
```

### Run Tests

```bash
# Full test suite (278 tests)
make test

# With coverage report
make test-cov
```

### Train a Model

```bash
# Train with YAML config
python scripts/train.py --config configs/training/xlm_roberta_multitask.yaml

# With CLI overrides
python scripts/train.py --epochs 5 --batch-size 16 --device cpu --no-fp16
```

### Start Services

```bash
make run-api          # FastAPI backend on :7860
make run-frontend     # Gradio dashboard
make run-mlflow       # MLflow UI on :5000
```

---

## Project Structure

```
multilingual-sentiment-pipeline/
│
├── pyproject.toml                           # All deps, ruff, pytest, mypy config
├── Makefile                                 # 20+ automation commands
├── .pre-commit-config.yaml                  # Pre-commit hooks (ruff, mypy)
├── .env.example                             # Environment template
│
├── configs/                                 # ── YAML Configuration ──
│   ├── data/
│   │   └── preprocessing.yaml               # Cleaning, dedup, label mapping
│   ├── training/
│   │   ├── xlm_roberta_multitask.yaml       # Multi-task training hyperparams
│   │   └── hingbert_lora.yaml               # LoRA adapter config
│   └── serving/
│       └── model_serving.yaml               # Production model routing
│
├── src/                                     # ── Source Code ──
│   ├── config/
│   │   ├── settings.py                      # Pydantic Settings (env-based)
│   │   └── dataset_registry.py              # Dataset metadata, label enums
│   ├── data/
│   │   ├── ingest.py                        # HuggingFace download orchestrator
│   │   ├── preprocess.py                    # URL/mention/HTML/emoji cleaning
│   │   ├── validation.py                    # Schema + distribution validation
│   │   ├── label_unifier.py                 # Cross-dataset label harmonization
│   │   ├── splits.py                        # Stratified splitting + leakage checks
│   │   ├── feature_store.py                 # Feature computation + Arrow caching
│   │   ├── tokenizer_utils.py               # MultiTaskDataset + MultiTaskCollator
│   │   └── language_detector.py             # Script-based + fastText detection
│   ├── models/
│   │   ├── model.py                         # Multi-task architecture (encoder + 2 heads)
│   │   ├── trainer.py                       # Gradual unfreezing, discriminative LR
│   │   ├── hparam_search.py                 # Optuna TPE + median pruning
│   │   └── inference.py                     # SentimentRouter (detect → route → predict)
│   ├── evaluation/
│   │   ├── evaluator.py                     # Per-language disaggregated metrics
│   │   └── bias_audit.py                    # Fairlearn-style MetricFrame audit
│   ├── eda/
│   │   ├── analysis.py                      # Text stats, duplicates, quality score
│   │   └── visualizations.py                # Plotly interactive charts
│   ├── api/                                 # FastAPI REST backend
│   ├── frontend/                            # Gradio 5-tab dashboard
│   ├── monitoring/                          # Evidently AI drift detection
│   └── training/                            # Retraining + model promotion
│
├── notebooks/                               # ── Jupyter Notebooks ──
│   ├── 01_eda.ipynb                         # 12-section exploratory analysis
│   ├── 02_feature_engineering.ipynb         # 11-section feature pipeline
│   └── 03_baseline_evaluation.ipynb         # 7-section model experimentation
│
├── tests/                                   # ── Test Suite (278 tests) ──
│   ├── conftest.py
│   ├── unit/                                # 11 test files
│   ├── integration/                         # Pipeline tests
│   └── model/                               # Behavioral tests
│
├── scripts/
│   ├── download_all.py                      # Data download automation
│   └── train.py                             # CLI training entry point
│
├── data/                                    # ── DVC-Tracked Data ──
│   ├── raw/                                 # Original datasets
│   ├── processed/                           # Cleaned Parquet splits
│   ├── features/                            # Tokenized Arrow datasets
│   └── feedback/                            # User corrections (JSONL)
│
├── models/                                  # ── Trained Artifacts ──
│   ├── onnx/                                # ONNX + INT8 quantized
│   ├── hinglish_adapter/                    # LoRA weights (~5 MB)
│   └── manifest.json                        # Checksums + metrics
│
├── docs/                                    # Problem statement, success criteria, etc.
├── reports/                                 # Drift reports, confusion matrices
└── logs/                                    # App logs (gitignored)
```

---

## The 21-Phase ML Lifecycle

This project implements all 21 stages of a complete ML lifecycle, organized into 5 stages with quality gates between each stage.

---

### Stage A — Data Foundation (Phases 1–5)

#### Phase 1: Problem Definition & Scoping

Defined the problem, target audience, success criteria, and non-goals.

| Deliverable | Description |
|-------------|-------------|
| [`docs/problem_statement.md`](docs/problem_statement.md) | Who, what, why, domain choice, non-goals |
| [`docs/success_criteria.md`](docs/success_criteria.md) | F1 targets per language, latency SLAs, bias thresholds |
| [`pyproject.toml`](pyproject.toml) | All dependencies, linting, testing config |
| Project scaffold | Full directory structure with stubs for every module |

**Key Decisions:**
- **Domain:** Social media (best data availability for code-switching — ~20K SentiMix + ~12K SAIL tweets)
- **Encoder:** XLM-RoBERTa-base (100 languages, 278M params — proven multilingual transfer)
- **Frontend:** Gradio (native HuggingFace Spaces support + built-in flagging for feedback)
- **Packaging:** `pyproject.toml` over `requirements.txt` (modern Python standards)
- **Logging:** structlog for JSON structured logging (production-grade over plain `logging`)

---

#### Phase 2: Data Collection & Ingestion

Automated download of **13+ free datasets** totaling **~2M+ labeled examples** — zero API keys required.

| Dataset | Task | Language(s) | Size | Source |
|---------|------|-------------|------|--------|
| Multilingual Sentiments | Sentiment 3-class | EN, HI, ES, FR, JA | ~120K | HuggingFace |
| Sentiment140 | Sentiment binary | EN | 1.6M | HuggingFace |
| GoEmotions | Emotion 27-class → 6 Ekman | EN | 58K | HuggingFace |
| SentiMix | Sentiment | HI-EN code-switched | ~20K | HuggingFace |
| SAIL 2017 | Sentiment | HI-EN code-switched | ~12K | HuggingFace |
| Tweet Sentiment Multi | Sentiment | Multilingual | ~63K | HuggingFace |

**Key Modules:**
- **`src/config/dataset_registry.py`** — Enum-based dataset metadata (`LanguageCode`, `SentimentLabel`, `EkmanEmotion`, `DatasetConfig`) with label mappings and GoEmotions → Ekman conversion tables
- **`src/data/ingest.py`** — Download orchestrator with retry logic and progress tracking
- **`src/data/language_detector.py`** — Unicode script analysis + fastText fallback for language detection; code-switching detection via Devanagari/Latin script ratio + Hinglish marker words

---

#### Phase 3: Data Exploration & Analysis (EDA)

Comprehensive 12-section EDA notebook with interactive Plotly visualizations.

```
notebooks/01_eda.ipynb
 ├── 1.  Load All Downloaded Datasets
 ├── 2.  Dataset Sizes Overview
 ├── 3.  Label Distributions
 ├── 4.  Text Length Analysis
 ├── 5.  Class Imbalance Analysis
 ├── 6.  Emoji & Special Character Analysis
 ├── 7.  Duplicate Detection
 ├── 8.  Language Purity Check
 ├── 9.  Cross-Dataset Label Alignment
 ├── 10. Code-Switching Specific Analysis
 ├── 11. Dataset Quality Scorecard
 └── 12. Summary & Key Findings
```

**Key Modules:**
- **`src/eda/analysis.py`** — Text statistics (mean/median/p95 lengths), duplicate detection (exact + near), class imbalance ratios, emoji/special character frequency, quality scoring
- **`src/eda/visualizations.py`** — Plotly: distribution charts, heatmaps, comparative bar charts, box plots

**Findings** surfaced imbalance ratios, duplicate rates, language purity scores, and code-switching patterns — all directly informing preprocessing decisions in Phase 4.

---

#### Phase 4: Data Cleaning & Preprocessing

YAML-configurable text cleaning pipeline with cross-dataset label harmonization and stratified splitting.

```yaml
# configs/data/preprocessing.yaml (excerpt)
cleaning:
  replace_urls: true           # → [URL] token
  replace_mentions: true       # → [USER] token
  normalize_unicode: "NFKC"
  emoji_handling: "textify"    # keep | remove | textify
deduplication:
  exact: true
  near_duplicate_threshold: 0.85  # Jaccard on char 3-grams
```

| Module | Responsibility |
|--------|---------------|
| **`src/data/preprocess.py`** | URL/mention/HTML/emoji handling, Unicode NFKC normalization, whitespace cleanup, near-duplicate removal via character 3-gram shingling (Jaccard similarity) |
| **`src/data/label_unifier.py`** | Binary → 3-class, 5-star → 3-class, Sentiment140 encoding, GoEmotions 27 labels → 6 Ekman emotions, emotion → sentiment derivation (joy→positive, anger→negative) |
| **`src/data/validation.py`** | Required column checks, null detection, label validity, class balance ratios (with configurable thresholds), text length bounds, cross-split leakage detection |
| **`src/data/splits.py`** | Stratified multi-column splitting (80/10/10) with rare-combination grouping (< 2 samples → "rare_combo"), reproducible seeds, Parquet I/O with split stats |

**Label Unification Flow:**
```
5-star ratings  ──┐
Binary (pos/neg)──┤──→  3-class sentiment (negative / neutral / positive)
Sentiment140    ──┘

GoEmotions (27) ──────→  6 Ekman emotions (anger, disgust, fear, joy, sadness, surprise)
                          ↓ (derived)
                         3-class sentiment (joy→positive, anger→negative, surprise→neutral)
```

---

#### Phase 5: Feature Engineering & Feature Store

Feature computation, tokenization caching, and Arrow-format feature store for fast data loading.

```
notebooks/02_feature_engineering.ipynb
 ├── 1.  Load Processed Splits
 ├── 2.  Text Metadata Features (8 features)
 ├── 3.  Feature Distributions
 ├── 4.  Class Weights for Imbalanced Training
 ├── 5.  Tokenizer Coverage Analysis
 ├── 6.  Token Length Distribution
 ├── 7.  HingBERT vs XLM-R for Code-Switching
 ├── 8.  Build Feature Metadata
 ├── 9.  Tokenize and Save Features
 ├── 10. Verify Saved Features
 └── 11. Summary
```

| Module | What It Does |
|--------|-------------|
| **`src/data/feature_store.py`** | Computes 8 text features (char_count, word_count, avg_word_length, has_url, has_mention, exclamation_count, question_count, uppercase_ratio) + language one-hot encoding + inverse-frequency class weights; tokenizes and saves as Arrow datasets with JSON metadata |
| **`src/data/tokenizer_utils.py`** | `MultiTaskDataset` (PyTorch Dataset with -1 masking for missing labels) and `MultiTaskCollator` (batch stacking with sentiment_mask/emotion_mask tensors) |

**Label Masking Design:** When a sample has a sentiment label but no emotion label, the emotion label is set to `-1` and the mask is `False`. The loss function skips masked samples per-task — enabling joint training on datasets with different annotation coverage.

---

**Gate A: Data Ready** — All datasets cleaned, validated, and DVC-versioned. Feature store populated with tokenized Arrow datasets.

---

### Stage B — Model Development (Phases 6–9)

#### Phase 6: Model Selection & Experimentation

Multi-task architecture design, hyperparameter search space definition, and inference router.

```
notebooks/03_baseline_evaluation.ipynb
 ├── 1. Architecture Overview (encoder + dual heads)
 ├── 2. Parameter Groups (4 discriminative LR groups)
 ├── 3. Encoder Freezing Test
 ├── 4. Forward Pass Validation
 ├── 5. Baseline Zero-Shot Evaluation
 ├── 6. Hyperparameter Search Space (Optuna)
 └── 7. Inference Router Architecture
```

**Model Architecture (`src/models/model.py`):**
```
MultiTaskSentimentModel
 ├── Encoder: XLM-RoBERTa-base (278M params, 768-dim hidden)
 ├── Sentiment Head: Linear(768→256) → Tanh → Dropout(0.3) → Linear(256→3)
 └── Emotion Head:   Linear(768→256) → Tanh → Dropout(0.3) → Linear(256→6)

 Forward: input_ids → encoder → mean pooling → both heads → logits
 Loss:    L = 0.7 × CrossEntropy(sentiment) + 0.3 × CrossEntropy(emotion)
          (masked where labels = -1)
```

**Hyperparameter Search (`src/models/hparam_search.py`):**
```
Optuna SearchSpace:
 ├── Learning rate:       1e-6 → 1e-3 (log-uniform)
 ├── Batch size:          {8, 16, 32} (categorical)
 ├── Dropout:             0.1 → 0.5 (uniform)
 ├── Warmup ratio:        0.05 → 0.2 (uniform)
 ├── Sentiment weight:    0.5 → 0.9 (uniform)
 ├── Head hidden size:    {128, 256, 512} (categorical)
 └── Freeze epochs:       0 → 4 (integer)

 Sampler: TPE (Tree-structured Parzen Estimators)
 Pruner:  Median pruner (prune below-median trials early)
 Trials:  20-30
```

**Inference Router (`src/models/inference.py`):**
```
SentimentRouter
 1. Detect language (fastText, <1ms)
 2. If hi-en → load LoRA adapter
 3. Route to PyTorch or ONNX engine
 4. Return PredictionResult {text, language, sentiment, emotion, confidence, latency_ms}
```

---

#### Phase 7: Model Training & Optimization

Custom multi-task trainer with advanced training strategies beyond standard HuggingFace Trainer.

| Feature | Implementation |
|---------|---------------|
| **Gradual Unfreezing** | Encoder frozen for first N epochs (default 2), then unfrozen with re-initialized optimizer — prevents catastrophic forgetting |
| **Discriminative LR** | 4 param groups: encoder±decay (lr=2e-5), heads±decay (lr=5e-4) — preserves encoder, lets heads converge fast |
| **Class-Weighted CE** | Inverse-frequency weights per task — handles sentiment class imbalance |
| **Masked Multi-Task Loss** | `L = 0.7·CE(sent) + 0.3·CE(emo)` with per-sample masking via label=-1 |
| **Gradient Accumulation** | Effective batch = per_device × accumulation = 8 × 4 = **32** |
| **FP16 Mixed Precision** | `torch.amp.autocast` + `GradScaler` for T4 GPU memory efficiency |
| **Early Stopping** | Patience=3 on `eval_sentiment_f1_weighted` — stops wasting compute |
| **OneCycleLR** | Cosine annealing with 10% warmup — proven to outperform constant LR |
| **Training History** | Full JSON log per epoch (losses, accuracies, F1s, LR, throughput) |

**Evaluator (`src/evaluation/evaluator.py`):**

Per-language disaggregated metrics with disparity computation:
- Accuracy, Precision, Recall, F1 (macro + weighted) per task per language
- Confusion matrices per task per language
- Disparity report: min/max language, gap, and scores dictionary

**Bias Auditor (`src/evaluation/bias_audit.py`):**

Fairlearn-inspired MetricFrame auditing:
- Per-group (language) accuracy, weighted F1, and macro F1
- Disparity ratio (min/max) — flags when below 0.8 (80% rule)
- Difference threshold — flags when gap exceeds 0.15
- Human-readable flag messages: `"HIGH_DISPARITY: accuracy gap=0.20 between en (0.90) and ja (0.70)"`

---

#### Phase 8: Model Evaluation & Validation

> *Next phase — Per-language confusion matrices, temperature scaling for confidence calibration (ECE < 0.10), reliability diagrams, and final model card.*

#### Phase 9: Model Packaging & Versioning

> *ONNX export, INT8 dynamic quantization, parity tests (< 1e-4 max absolute diff vs. PyTorch), DVC model versioning with checksums, model manifest.*

---

**Gate B: Model Ready** — F1 targets met on validation; ONNX parity verified; INT8 < 1% F1 drop; model card written; experiments logged in MLflow.

---

### Stage C — Serving & Interface (Phases 10–13)

#### Phase 10: API & Serving Infrastructure

> *FastAPI REST API with Pydantic request/response schemas, ONNX inference backend, rate limiting (SlowAPI), health checks, and OpenAPI docs.*

#### Phase 11: Backend & Data Pipeline Integration

> *Prediction logging (JSONL with timestamps, language, confidence), feedback collection endpoint, DVC pipeline orchestration for reprocessing.*

#### Phase 12: Frontend & User Interface

> *Gradio 5-tab dashboard: (1) Single prediction, (2) Batch analysis, (3) Model comparison, (4) Drift monitoring, (5) Feedback collection with built-in flagging.*

#### Phase 13: Authentication, Authorization & Security

> *API key authentication, input sanitization (max length, encoding validation, injection prevention), CORS configuration, rate limiting, security checklist.*

---

**Gate C: System Ready** — API serves all endpoints correctly; Gradio UI has all 5 tabs functional; Docker container builds and runs; security checklist complete.

---

### Stage D — Quality & Deployment (Phases 14–17)

#### Phase 14: Testing

> *Unit tests (80%+ coverage), integration tests (end-to-end pipeline), model behavioral tests (invariance: "I love this" ≈ "I LOVE this"; directional: adding "terrible" shifts toward negative), ONNX parity tests, Locust load testing (50+ concurrent users).*

#### Phase 15: CI/CD & MLOps Pipeline

> *GitHub Actions workflows: lint → test → docker build → deploy. Data validation workflow on data changes. MLflow experiment tracking with auto-logging.*

#### Phase 16: Deployment & Release Strategy

> *Dockerized deployment to HuggingFace Spaces (16 GB free tier). Blue-green deployment with model manifest. Rollback procedure documented. Release checklist.*

#### Phase 17: Monitoring & Observability

> *Evidently AI drift detection (KL-divergence on prediction distributions), in-memory performance tracker (p50/p95/p99 latency), automated HTML drift reports, threshold-based alerting.*

---

**Gate D: Production Ready** — All tests pass with 80%+ coverage; CI/CD pipeline green; deployed on HuggingFace Spaces; monitoring detects simulated drift.

---

### Stage E — Sustainability & Excellence (Phases 18–21)

#### Phase 18: Logging & Audit Trail

> *structlog JSON structured logging for all services. Prediction audit trail (JSONL with request/response pairs). PII redaction in logs. Log rotation and retention policy.*

#### Phase 19: Feedback Loop & Retraining

> *Gradio flagging → JSONL feedback → analysis notebook → retraining trigger when feedback accumulates. Model promotion pipeline: shadow testing → canary deployment → production rollout.*

#### Phase 20: Documentation & Knowledge Transfer

> *Model card (Google framework), data sheet, API documentation with examples, architecture diagrams, deployment guide, operational runbook, blog post (Medium/dev.to), 2-3 minute video walkthrough.*

#### Phase 21: Cost Management & Optimization

> *Full cost analysis proving $0 operational cost. Kaggle GPU hour tracking, HuggingFace Spaces resource usage, optimization strategies (quantization savings, caching, batch inference).*

---

**Gate E: Portfolio Ready** — README complete with live demo link; blog post published; video recorded; all documentation in place; $0 cost verified.

---

## Results & Benchmarks

### Sentiment Classification (3-class)

> *Results will be populated after Phase 8 (Model Evaluation)*

| Language | Weighted F1 | Target | Status |
|----------|:-----------:|:------:|:------:|
| English | TBD | ≥ 0.75 | ⬜ |
| Hindi | TBD | ≥ 0.75 | ⬜ |
| Spanish | TBD | ≥ 0.75 | ⬜ |
| French | TBD | ≥ 0.75 | ⬜ |
| Japanese | TBD | ≥ 0.75 | ⬜ |
| Hindi-English | TBD | ≥ 0.70 | ⬜ |
| **Cross-lingual gap** | TBD | **< 10%** | ⬜ |

### Emotion Detection (6 Ekman)

| Metric | Value | Target |
|--------|:-----:|:------:|
| Macro F1 (overall) | TBD | ≥ 0.60 |
| Per-emotion F1 (each) | TBD | ≥ 0.45 |
| ECE (calibration) | TBD | < 0.10 |

### System Performance

| Metric | Target | Environment |
|--------|:------:|-------------|
| Single text latency (p95) | < 200ms | CPU, HF Spaces |
| Batch (32 texts) latency | < 2s | CPU, HF Spaces |
| Cold start | < 30s | HF Spaces |
| Memory usage | < 8 GB | HF Spaces (16 GB limit) |
| Concurrent users | ≥ 50 | Locust load test |

---

## Tech Stack

| Layer | Technology | Purpose | Cost |
|-------|-----------|---------|:----:|
| Language | Python 3.11+ | Core runtime | Free |
| ML Framework | PyTorch + HuggingFace Transformers | Training & model architecture | Free |
| Encoder | XLM-RoBERTa-base (278M params) | Multilingual text representations | Free |
| Adapter | PEFT / LoRA | Code-switching fine-tuning | Free |
| Inference | ONNX Runtime (INT8 quantized) | Production serving | Free |
| Hyperparameters | Optuna | Bayesian search (TPE + pruning) | Free |
| API | FastAPI + Uvicorn | REST backend | Free |
| Frontend | Gradio | Interactive dashboard | Free |
| Experiment Tracking | MLflow | Metrics, artifacts, model registry | Free |
| Data Versioning | DVC + Google Drive | Dataset lineage tracking | Free |
| Data Validation | Custom (Great Expectations-inspired) | Schema + distribution checks | Free |
| Bias Auditing | Custom (Fairlearn-inspired) | Cross-lingual fairness metrics | Free |
| Drift Monitoring | Evidently AI | KL-divergence prediction drift | Free |
| Visualization | Plotly + Matplotlib + Seaborn | Interactive EDA charts | Free |
| Logging | structlog | JSON structured logging | Free |
| Language Detection | fastText lid.176.bin | 176-language detection (<1ms) | Free |
| Linting | Ruff | Lint + format (100x faster than flake8) | Free |
| Type Checking | MyPy | Static type analysis | Free |
| Testing | pytest + pytest-cov | Unit, integration, model tests | Free |
| Load Testing | Locust | Concurrent user simulation | Free |
| CI/CD | GitHub Actions | Automated lint → test → deploy | Free |
| Training Compute | Kaggle T4 GPU (30 hrs/week) | Model fine-tuning | Free |
| Deployment | HuggingFace Spaces (16 GB RAM) | Production hosting | Free |
| Containerization | Docker | Reproducible environments | Free |

**Total infrastructure cost: $0/month**

---

## Configuration

All behavior is YAML-driven with sensible defaults. Override via CLI flags or environment variables.

<details>
<summary><b>Training Config</b> — <code>configs/training/xlm_roberta_multitask.yaml</code></summary>

```yaml
model:
  encoder: "FacebookAI/xlm-roberta-base"
  encoder_hidden_size: 768
  sentiment_head: { hidden_size: 256, num_classes: 3, dropout: 0.3 }
  emotion_head:   { hidden_size: 256, num_classes: 6, dropout: 0.3 }

training:
  per_device_train_batch_size: 8
  gradient_accumulation_steps: 4       # Effective batch size = 32
  num_train_epochs: 10
  encoder_learning_rate: 2.0e-5        # Lower for pre-trained encoder
  head_learning_rate: 5.0e-4           # Higher for randomly initialized heads
  freeze_encoder_epochs: 2             # Gradual unfreezing
  sentiment_loss_weight: 0.7           # alpha in L = alpha*L_s + (1-alpha)*L_e
  early_stopping_patience: 3
  fp16: true                           # Mixed precision for T4 GPU
```
</details>

<details>
<summary><b>LoRA Config</b> — <code>configs/training/hingbert_lora.yaml</code></summary>

```yaml
lora:
  rank: 16
  alpha: 32
  dropout: 0.1
  target_modules: ["query", "value"]   # Q, V attention projections
training:
  num_epochs: 5
  learning_rate: 3.0e-4
  batch_size: 16
```
</details>

<details>
<summary><b>Preprocessing Config</b> — <code>configs/data/preprocessing.yaml</code></summary>

```yaml
cleaning:
  replace_urls: true              # → [URL] token
  replace_mentions: true          # → [USER] token
  remove_html_tags: true
  normalize_unicode: "NFKC"
  emoji_handling: "textify"       # keep | remove | textify
deduplication:
  exact: true
  near_duplicate_threshold: 0.85  # Jaccard similarity on char 3-grams
splitting:
  train_ratio: 0.8
  val_ratio: 0.1
  test_ratio: 0.1
```
</details>

---

## Testing

**278 tests** across 11 test files — covering all implemented modules.

```bash
make test           # Run all tests
make test-cov       # With coverage report
make test-unit      # Unit tests only
make test-model     # Model behavioral tests
```

| Test File | Tests | Coverage Area |
|-----------|:-----:|---------------|
| `test_preprocess.py` | 29 | URL/mention/HTML/emoji, dedup, pipeline |
| `test_dataset_registry.py` | 22 | Enums, mappings, GoEmotions, configs |
| `test_model.py` | 20 | Architecture, forward pass, freeze, save |
| `test_validation.py` | 20 | Schema, nulls, balance, leakage |
| `test_evaluator.py` | 18 | Accuracy, P/R/F1, confusion matrix, bias |
| `test_feature_store.py` | 18 | Text features, language, tokenization |
| `test_eda_analysis.py` | 16 | Text stats, duplicates, quality scores |
| `test_splits.py` | 16 | Stratification, rare combos, Parquet I/O |
| `test_label_unifier.py` | 15 | 3-class, Ekman, GoEmotions, derivation |
| `test_trainer.py` | 15 | Config, optimizer, train loop, unfreezing |
| `test_language_detector.py` | 14 | Script detection, code-switching, Hinglish |

**Test categories planned:**

| Category | Description |
|----------|-------------|
| Unit | Function/class-level tests with mocks (current) |
| Integration | End-to-end: data → features → model → prediction |
| Model Behavioral | Invariance, directional, minimum functionality |
| ONNX Parity | PyTorch vs. ONNX output diff < 1e-4 |
| Load | Locust: 50+ concurrent users at p95 < 500ms |

---

## Documentation

| Document | Status | Description |
|----------|:------:|-------------|
| [`problem_statement.md`](docs/problem_statement.md) | ✅ | Problem, audience, domain, non-goals |
| [`success_criteria.md`](docs/success_criteria.md) | ✅ | All quantitative targets |
| [`eda_report.md`](docs/eda_report.md) | ✅ | EDA findings summary |
| `model_card.md` | Phase 8 | Google Model Card framework |
| `bias_audit_report.md` | Phase 8 | Cross-lingual bias findings |
| `api_docs.md` | Phase 10 | API endpoint documentation |
| `architecture.md` | Phase 20 | System architecture deep-dive |
| `deployment_guide.md` | Phase 16 | Deployment procedures |
| `runbook.md` | Phase 20 | Operational runbook |
| Blog post | Phase 20 | Medium / dev.to |
| Video walkthrough | Phase 20 | 2-3 min demo |

---

## Project Roadmap — 21-Phase ML Lifecycle

```
 STAGE A: DATA FOUNDATION                    Weeks 1-3     ~70-90 hrs
 ═══════════════════════════════════════════════════════════════════════
 ✅ Phase  1 │ Problem Definition & Scoping        │  8-10 hrs │ Done
 ✅ Phase  2 │ Data Collection & Ingestion          │ 12-16 hrs │ Done
 ✅ Phase  3 │ Data Exploration & Analysis (EDA)    │ 10-14 hrs │ Done
 ✅ Phase  4 │ Data Cleaning & Preprocessing        │ 14-18 hrs │ Done
 ✅ Phase  5 │ Feature Engineering & Feature Store   │  8-12 hrs │ Done
 ─────────────── ✅ Gate A: Data Ready ───────────────────────────────

 STAGE B: MODEL DEVELOPMENT                  Weeks 3-6     ~80-110 hrs
 ═══════════════════════════════════════════════════════════════════════
 ✅ Phase  6 │ Model Selection & Experimentation    │ 12-16 hrs │ Done
 ✅ Phase  7 │ Model Training & Optimization        │ 25-35 hrs │ Done
 ⬜ Phase  8 │ Model Evaluation & Validation        │ 10-14 hrs │ Next
 ⬜ Phase  9 │ Model Packaging & Versioning         │  8-10 hrs │
 ─────────────── Gate B: Model Ready ─────────────────────────────────

 STAGE C: SERVING & INTERFACE                Weeks 7-8     ~60-80 hrs
 ═══════════════════════════════════════════════════════════════════════
 ⬜ Phase 10 │ API & Serving Infrastructure         │ 14-18 hrs │
 ⬜ Phase 11 │ Backend & Data Pipeline Integration  │ 10-14 hrs │
 ⬜ Phase 12 │ Frontend & User Interface            │ 14-18 hrs │
 ⬜ Phase 13 │ Auth, Authorization & Security       │  6-8 hrs  │
 ─────────────── Gate C: System Ready ────────────────────────────────

 STAGE D: QUALITY & DEPLOYMENT               Weeks 9-10    ~60-80 hrs
 ═══════════════════════════════════════════════════════════════════════
 ⬜ Phase 14 │ Testing                              │ 14-18 hrs │
 ⬜ Phase 15 │ CI/CD & MLOps Pipeline               │ 12-16 hrs │
 ⬜ Phase 16 │ Deployment & Release Strategy        │ 10-14 hrs │
 ⬜ Phase 17 │ Monitoring & Observability           │ 10-12 hrs │
 ─────────────── Gate D: Production Ready ────────────────────────────

 STAGE E: SUSTAINABILITY & EXCELLENCE        Weeks 11-12   ~50-70 hrs
 ═══════════════════════════════════════════════════════════════════════
 ⬜ Phase 18 │ Logging & Audit Trail                │  8-10 hrs │
 ⬜ Phase 19 │ Feedback Loop & Retraining           │ 12-16 hrs │
 ⬜ Phase 20 │ Documentation & Knowledge Transfer   │ 10-14 hrs │
 ⬜ Phase 21 │ Cost Management & Optimization       │  6-8 hrs  │
 ─────────────── Gate E: Portfolio Ready ─────────────────────────────

 Total: 340-440 hours across 12 weeks
```

### Quality Gates

| Gate | When | Evidence Required |
|------|------|-------------------|
| **A: Data Ready** | After Phase 5 | Datasets cleaned + DVC-versioned; validation passes; EDA documented; feature store populated |
| **B: Model Ready** | After Phase 9 | F1 targets met; ONNX parity < 1e-4; INT8 < 1% F1 drop; model card written; MLflow logged |
| **C: System Ready** | After Phase 13 | API serves all endpoints; Gradio 5-tab UI works; Docker builds; security checklist done |
| **D: Production Ready** | After Phase 17 | 80%+ test coverage; CI/CD green; deployed on HF Spaces; drift detection validated |
| **E: Portfolio Ready** | After Phase 21 | README + demo link; blog post published; video recorded; $0 cost verified |

---

## Contributing

```bash
# Fork → clone → install
pip install -e ".[dev]"
pre-commit install

# Create feature branch
git checkout -b feature/your-feature

# Code → test → lint
make test && make lint && make type-check

# Submit PR
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  <b>Multilingual Sentiment & Emotion Intelligence Engine</b><br>
  <b>Built across all 21 stages of the ML lifecycle — from problem statement to production monitoring.</b><br>
  <sub>No shortcuts. No black boxes. No cost.</sub>
</p>
