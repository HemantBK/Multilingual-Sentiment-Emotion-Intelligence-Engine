# Problem Statement

## What Problem Are We Solving?

Organizations operating in multilingual markets need to understand public sentiment across languages in real time. Social media posts, product reviews, and customer feedback arrive in multiple languages, often with code-switching (mixing languages within a single text). Existing sentiment analysis tools are predominantly English-only or require expensive commercial APIs.

**We are building a production-grade multilingual sentiment and emotion analysis pipeline** that analyzes social media text across five languages (English, Hindi, Spanish, French, Japanese) plus Hindi-English code-switched text, using entirely free and open-source infrastructure.

## For Whom?

- **Developers** building multilingual NLP applications who need a reference implementation
- **Researchers** studying cross-lingual sentiment transfer and code-switching
- **Small teams and startups** that need multilingual sentiment analysis but cannot afford commercial APIs
- **Portfolio demonstration** of end-to-end ML engineering skills across all 21 lifecycle phases

## Why It Matters

1. **Language coverage gap**: Most open-source sentiment tools only support English. Hindi, Japanese, and code-switched text are severely underserved.
2. **Cost barrier**: Commercial APIs (Google NLP, AWS Comprehend, Azure Text Analytics) charge per request. This pipeline runs at zero cost.
3. **Bias transparency**: Commercial tools are black boxes. Our pipeline includes a full cross-lingual bias audit documenting performance disparities.
4. **Code-switching is ignored**: ~350 million Hindi-English bilingual speakers regularly mix languages. Almost no production tools handle this.

## What Does the System Do?

Given a piece of text (social media post, tweet, comment), the system:

1. **Detects the language** (including code-switching detection)
2. **Classifies sentiment** as positive, neutral, or negative with a confidence score
3. **Detects emotions** from 6 Ekman categories (anger, disgust, fear, joy, sadness, surprise)
4. **Routes appropriately**: monolingual text uses the base model; Hindi-English code-switched text uses a specialized LoRA adapter

## Domain: Social Media

Social media is the optimal domain for three reasons:

1. **Data availability**: The only domain where free Hindi-English code-switching sentiment data exists at scale (~20K SentiMix tweets + ~12K SAIL 2017 tweets)
2. **Model alignment**: The best pre-trained model (cardiffnlp/twitter-xlm-roberta-base-sentiment) is trained on tweets, maximizing transfer learning
3. **Practical value**: Social media monitoring is one of the most common real-world applications of sentiment analysis

## What This Project is NOT (Non-Goals for V1)

- **Not a streaming system**: We process text in batch/request mode, not real-time streaming ingestion
- **Not an aspect-based analyzer**: We do document-level sentiment, not aspect-level (e.g., "battery life is great but camera is bad")
- **Not a sarcasm detector**: Sarcasm and irony detection are out of scope for V1
- **Not a content moderation tool**: We detect sentiment/emotion, not toxicity or hate speech
- **Not a paid service**: This runs entirely on free infrastructure with zero credit card requirements

## Technical Approach (High Level)

1. **Base model**: XLM-RoBERTa-base (278M parameters) fine-tuned with multi-task learning (sentiment + emotion heads)
2. **Code-switching**: LoRA adapter (rank=16) on the base model, fine-tuned on Hinglish data
3. **Language detection**: fastText lid.176.bin (<1ms, 176 languages)
4. **Production serving**: ONNX export with INT8 quantization for CPU inference on HuggingFace Spaces
5. **Training**: Kaggle T4 GPU (30 free hours/week)
6. **Experiment tracking**: MLflow (local)
7. **Bias auditing**: Fairlearn MetricFrame disaggregated by language

## Dataset Scale

~2M+ labeled examples assembled from 13+ free datasets across sentiment, emotion, and code-switching tasks. All downloadable via `load_dataset()` or GitHub clone with no API keys.
