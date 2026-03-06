# Exploratory Data Analysis Report

> **Status**: Template — to be populated after running `notebooks/01_eda.ipynb`
>
> **Last updated**: TBD

## 1. Data Volume Summary

| Dataset | Samples | Languages | Label Schema | Domain |
|---------|---------|-----------|-------------|--------|
| multilingual_sentiments | ~296K | en, hi, es, fr, ja | pos/neu/neg | Mixed |
| tweet_sentiment_multi | ~24.3K | en, hi, es, fr | neg/neu/pos | Twitter |
| sentiment140 | 200K (capped) | en | binary | Twitter |
| indic_sentiment | ~5K | hi | pos/neg/neu | Product |
| allocine | 50K (capped) | fr | binary | Movie |
| wrime | ~35K | ja | polarity + 8 emotions | Microblog |
| go_emotions | ~58K | en | 27 emotions | Reddit |
| brighter | ~100K | en, es, fr, hi | 6 Ekman | Mixed |
| sentimix | ~20K | hi-en | pos/neg/neu | Twitter |

**Total**: ~TBD labeled examples

## 2. Label Distribution Findings

### 2.1 Overall Balance
- *TBD: Are labels balanced across the core multilingual_sentiments dataset?*
- *TBD: Which label is most common? Least common?*

### 2.2 Per-Language Balance
- *TBD: Does each language have roughly equal label distribution?*
- *TBD: Which language has the highest imbalance ratio?*

### 2.3 Imbalance Strategy Decision
- **Chosen approach**: *TBD (class-weighted loss / oversampling / stratified sampling)*
- **Rationale**: *TBD*

## 3. Text Length Analysis

| Language | Avg Words | Median Words | Min | Max | Observations |
|----------|-----------|-------------|-----|-----|-------------|
| English | TBD | TBD | TBD | TBD | |
| Hindi | TBD | TBD | TBD | TBD | |
| Spanish | TBD | TBD | TBD | TBD | |
| French | TBD | TBD | TBD | TBD | |
| Japanese | TBD | TBD | TBD | TBD | Word count differs due to tokenization |
| Hinglish | TBD | TBD | TBD | TBD | |

### Decision: Minimum Text Length
- **Threshold**: *TBD tokens after cleaning*
- **Samples removed**: *TBD%*

## 4. Duplicate Analysis

| Dataset | Exact Duplicates | Duplicate % | Near-Duplicate Rate |
|---------|-----------------|-------------|-------------------|
| *TBD* | *TBD* | *TBD* | *TBD* |

### Decision: Deduplication
- **Approach**: Remove exact duplicates (keep first). Flag near-duplicates for review.
- **Impact**: *TBD samples removed*

## 5. Language Purity

| Language | Samples Checked | Mismatches | Mismatch Rate | Avg Confidence |
|----------|----------------|------------|---------------|----------------|
| *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### Decision: Language Mismatch Handling
- **Approach**: *Remove samples where fastText disagrees with high confidence (>0.8)*
- **Exceptions**: Code-switching datasets are exempt

## 6. Emoji & Special Characters

- **Emoji prevalence**: *TBD% of samples contain emojis*
- **Most common emojis**: *TBD*
- **URL prevalence**: *TBD% of samples contain URLs*
- **Mention prevalence**: *TBD% of samples contain @mentions*

### Decision: Emoji Handling
- **Approach**: *TBD (keep / remove / textify)*
- **Rationale**: *TBD*

## 7. Code-Switching Analysis (SentiMix)

- **Romanized Hinglish** (Latin script only): *TBD%*
- **Mixed script** (Devanagari + Latin): *TBD%*
- **Average mixing ratio**: *TBD*

### Implications
- *TBD: How does this affect model choice and tokenizer selection?*

## 8. Cross-Dataset Label Alignment

- *TBD: Do "positive" labels mean the same thing across datasets?*
- *TBD: Any edge cases where label definitions diverge?*

## 9. Dataset Quality Scorecard

| Dataset | Completeness | Label Consistency | Text Quality | Duplicate Rate | Overall |
|---------|-------------|-------------------|-------------|----------------|---------|
| *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

## 10. Key Decisions for Phase 4 (Preprocessing)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Class imbalance | *TBD* | |
| Min text length | *TBD* tokens | |
| Deduplication | Exact + near (Jaccard >= 0.85) | |
| Emoji handling | *TBD* | |
| Language mismatches | Remove if LID confidence > 0.8 | |
| Sentiment140 mapping | 0→neg, 4→pos, no neutral | |
| Allocine mapping | 0→neg, 1→pos, no neutral | |
| Amazon stars mapping | 1-2→neg, 3→neu, 4-5→pos | |
| GoEmotions → Ekman | Map 27 → 6 using `GOEMOTIONS_TO_EKMAN` | |
