"""Feature store: tokenization, metadata caching, and Arrow dataset management.

Handles the transformation from cleaned text DataFrames to tokenized
Arrow datasets ready for model training. Supports:
- XLM-RoBERTa tokenization for multi-task model
- HingBERT tokenization for code-switching LoRA adapter
- Text metadata features (length, language indicators)
- Caching tokenized datasets to disk for fast reloading
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config.dataset_registry import Language, SentimentLabel, EkmanEmotion
from src.config.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)

FEATURES_DIR = PROJECT_ROOT / "data" / "features"


# ── Feature Metadata ───────────────────────────────────────────────────────


@dataclass
class FeatureMetadata:
    """Metadata about a tokenized feature set."""

    tokenizer_name: str
    max_length: int
    num_samples: int
    num_languages: int
    languages: list[str]
    has_sentiment_labels: bool = False
    has_emotion_labels: bool = False
    sentiment_label_counts: dict[int, int] = field(default_factory=dict)
    emotion_label_counts: dict[str, int] = field(default_factory=dict)
    vocab_size: int = 0
    avg_token_length: float = 0.0
    truncation_rate: float = 0.0

    def to_dict(self) -> dict:
        return {
            "tokenizer_name": self.tokenizer_name,
            "max_length": self.max_length,
            "num_samples": self.num_samples,
            "num_languages": self.num_languages,
            "languages": self.languages,
            "has_sentiment_labels": self.has_sentiment_labels,
            "has_emotion_labels": self.has_emotion_labels,
            "sentiment_label_counts": self.sentiment_label_counts,
            "emotion_label_counts": self.emotion_label_counts,
            "vocab_size": self.vocab_size,
            "avg_token_length": self.avg_token_length,
            "truncation_rate": self.truncation_rate,
        }

    @classmethod
    def from_dict(cls, d: dict) -> FeatureMetadata:
        return cls(**d)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> FeatureMetadata:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ── Text Feature Engineering ───────────────────────────────────────────────


def compute_text_features(df: pd.DataFrame, text_column: str = "text_cleaned") -> pd.DataFrame:
    """Compute text-level metadata features for each sample.

    Features added:
    - char_count: Number of characters
    - word_count: Number of whitespace-delimited tokens
    - avg_word_length: Average word length
    - has_url: Whether text contains [URL] token
    - has_mention: Whether text contains [USER] token
    - exclamation_count: Number of exclamation marks
    - question_count: Number of question marks
    - uppercase_ratio: Fraction of uppercase characters

    Args:
        df: DataFrame with cleaned text column.
        text_column: Column containing text.

    Returns:
        DataFrame with added feature columns.
    """
    df = df.copy()
    texts = df[text_column].astype(str)

    df["char_count"] = texts.str.len()
    df["word_count"] = texts.str.split().str.len()
    df["avg_word_length"] = texts.apply(_avg_word_length)
    df["has_url"] = texts.str.contains(r"\[URL\]", regex=True).astype(int)
    df["has_mention"] = texts.str.contains(r"\[USER\]", regex=True).astype(int)
    df["exclamation_count"] = texts.str.count("!")
    df["question_count"] = texts.str.count(r"\?")
    df["uppercase_ratio"] = texts.apply(_uppercase_ratio)

    return df


def _avg_word_length(text: str) -> float:
    """Average word length in a text string."""
    words = text.split()
    if not words:
        return 0.0
    return sum(len(w) for w in words) / len(words)


def _uppercase_ratio(text: str) -> float:
    """Fraction of alphabetic characters that are uppercase."""
    alpha_chars = [c for c in text if c.isalpha()]
    if not alpha_chars:
        return 0.0
    return sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)


def compute_language_features(
    df: pd.DataFrame,
    language_column: str = "language",
) -> pd.DataFrame:
    """Add one-hot encoded language indicator features.

    Args:
        df: DataFrame with language column.
        language_column: Column containing language codes.

    Returns:
        DataFrame with lang_* indicator columns.
    """
    df = df.copy()
    if language_column not in df.columns:
        return df

    for lang in Language:
        col_name = f"lang_{lang.value.replace('-', '_')}"
        df[col_name] = (df[language_column] == lang.value).astype(int)

    return df


def compute_class_weights(
    labels: pd.Series,
    num_classes: int | None = None,
) -> dict[int, float]:
    """Compute inverse-frequency class weights for imbalanced datasets.

    Uses the formula: weight_i = n_samples / (n_classes * count_i)

    Args:
        labels: Series of integer labels.
        num_classes: Number of classes. Inferred from data if None.

    Returns:
        Dict mapping label -> weight.
    """
    counts = labels.value_counts()
    n_samples = len(labels)
    if num_classes is None:
        num_classes = len(counts)

    weights = {}
    for label, count in counts.items():
        weights[int(label)] = n_samples / (num_classes * count)

    return weights


# ── Tokenization Pipeline ──────────────────────────────────────────────────


def tokenize_dataset(
    df: pd.DataFrame,
    tokenizer_name: str = "FacebookAI/xlm-roberta-base",
    text_column: str = "text_cleaned",
    max_length: int = 128,
    return_tensors: bool = False,
) -> dict:
    """Tokenize a DataFrame using a HuggingFace tokenizer.

    Args:
        df: DataFrame with text column.
        tokenizer_name: HuggingFace tokenizer name or path.
        text_column: Column containing text to tokenize.
        max_length: Maximum sequence length.
        return_tensors: Whether to return PyTorch tensors.

    Returns:
        Dict with keys: input_ids, attention_mask, token_type_ids (if applicable),
        plus original DataFrame columns for labels/metadata.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    texts = df[text_column].astype(str).tolist()

    encodings = tokenizer(
        texts,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt" if return_tensors else None,
    )

    result = {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
    }

    if "token_type_ids" in encodings:
        result["token_type_ids"] = encodings["token_type_ids"]

    return result


def compute_tokenization_stats(
    df: pd.DataFrame,
    tokenizer_name: str = "FacebookAI/xlm-roberta-base",
    text_column: str = "text_cleaned",
    max_length: int = 128,
) -> dict:
    """Compute tokenization statistics without storing full token arrays.

    Useful for understanding truncation rates and token length distribution
    without requiring the full tokenized output in memory.

    Args:
        df: DataFrame with text column.
        tokenizer_name: HuggingFace tokenizer name.
        text_column: Column containing text.
        max_length: Maximum sequence length.

    Returns:
        Dict with token length statistics.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    texts = df[text_column].astype(str).tolist()

    # Tokenize without padding to get true lengths
    encodings = tokenizer(texts, truncation=False, padding=False)
    lengths = [len(ids) for ids in encodings["input_ids"]]

    truncated = sum(1 for l in lengths if l > max_length)

    return {
        "total_samples": len(lengths),
        "mean_tokens": float(np.mean(lengths)),
        "median_tokens": float(np.median(lengths)),
        "std_tokens": float(np.std(lengths)),
        "min_tokens": int(min(lengths)),
        "max_tokens": int(max(lengths)),
        "q95_tokens": float(np.percentile(lengths, 95)),
        "q99_tokens": float(np.percentile(lengths, 99)),
        "truncated_count": truncated,
        "truncation_rate": round(truncated / len(lengths) * 100, 2),
        "max_length": max_length,
        "vocab_size": tokenizer.vocab_size,
    }


# ── Arrow Dataset Creation ─────────────────────────────────────────────────


def create_hf_dataset(
    df: pd.DataFrame,
    tokenizer_name: str = "FacebookAI/xlm-roberta-base",
    text_column: str = "text_cleaned",
    sentiment_column: str | None = "sentiment_label",
    emotion_column: str | None = "emotion_label",
    max_length: int = 128,
) -> "Dataset":
    """Create a HuggingFace Dataset from a DataFrame, with tokenization.

    Tokenizes text and maps labels to model-ready format.

    Args:
        df: Processed DataFrame.
        tokenizer_name: HuggingFace tokenizer identifier.
        text_column: Column with cleaned text.
        sentiment_column: Column with sentiment labels (optional).
        emotion_column: Column with emotion labels (optional).
        max_length: Max sequence length for tokenization.

    Returns:
        HuggingFace Dataset with tokenized inputs and labels.
    """
    from datasets import Dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Build dataset dict
    data_dict: dict[str, list] = {
        "text": df[text_column].astype(str).tolist(),
    }

    # Add sentiment labels
    if sentiment_column and sentiment_column in df.columns:
        data_dict["sentiment_label"] = df[sentiment_column].astype(int).tolist()

    # Add emotion labels (convert to integer index)
    if emotion_column and emotion_column in df.columns:
        emotion_to_idx = {e.value: i for i, e in enumerate(EkmanEmotion)}
        emotion_labels = []
        for val in df[emotion_column]:
            if isinstance(val, str) and val in emotion_to_idx:
                emotion_labels.append(emotion_to_idx[val])
            else:
                emotion_labels.append(-1)  # Missing/invalid
        data_dict["emotion_label"] = emotion_labels

    # Add language column if present
    if "language" in df.columns:
        data_dict["language"] = df["language"].tolist()

    dataset = Dataset.from_dict(data_dict)

    # Tokenize
    def _tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            max_length=max_length,
            padding="max_length",
            truncation=True,
        )

    dataset = dataset.map(_tokenize_fn, batched=True, desc="Tokenizing")

    return dataset


# ── Cache Management ───────────────────────────────────────────────────────


def save_features(
    dataset: "Dataset",
    split_name: str,
    output_dir: str | Path | None = None,
    metadata: FeatureMetadata | None = None,
) -> Path:
    """Save a tokenized HuggingFace Dataset to Arrow format on disk.

    Args:
        dataset: Tokenized HuggingFace Dataset.
        split_name: Name of the split (e.g., "train", "val", "test").
        output_dir: Directory to save features. Defaults to data/features/.
        metadata: Optional metadata to save alongside.

    Returns:
        Path to the saved dataset directory.
    """
    if output_dir is None:
        output_dir = FEATURES_DIR

    output_dir = Path(output_dir)
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    dataset.save_to_disk(str(split_dir))
    logger.info(f"Saved {split_name} features ({len(dataset)} samples) -> {split_dir}")

    if metadata:
        metadata.save(output_dir / f"{split_name}_metadata.json")

    return split_dir


def load_features(
    split_name: str,
    input_dir: str | Path | None = None,
) -> "Dataset":
    """Load a cached tokenized HuggingFace Dataset from disk.

    Args:
        split_name: Name of the split to load.
        input_dir: Directory containing features. Defaults to data/features/.

    Returns:
        HuggingFace Dataset.
    """
    from datasets import load_from_disk

    if input_dir is None:
        input_dir = FEATURES_DIR

    split_dir = Path(input_dir) / split_name
    if not split_dir.exists():
        raise FileNotFoundError(f"Feature cache not found at {split_dir}")

    dataset = load_from_disk(str(split_dir))
    logger.info(f"Loaded {split_name} features: {len(dataset)} samples")
    return dataset


def build_feature_metadata(
    df: pd.DataFrame,
    tokenizer_name: str,
    max_length: int,
    text_column: str = "text_cleaned",
    sentiment_column: str | None = "sentiment_label",
    emotion_column: str | None = "emotion_label",
    language_column: str = "language",
) -> FeatureMetadata:
    """Build feature metadata from a processed DataFrame.

    Args:
        df: Processed DataFrame.
        tokenizer_name: Tokenizer used.
        max_length: Max sequence length.
        text_column: Text column name.
        sentiment_column: Sentiment label column.
        emotion_column: Emotion label column.
        language_column: Language column.

    Returns:
        FeatureMetadata with dataset statistics.
    """
    languages = []
    if language_column in df.columns:
        languages = sorted(df[language_column].unique().tolist())

    sentiment_counts = {}
    has_sentiment = False
    if sentiment_column and sentiment_column in df.columns:
        has_sentiment = True
        sentiment_counts = df[sentiment_column].value_counts().to_dict()
        sentiment_counts = {int(k): int(v) for k, v in sentiment_counts.items()}

    emotion_counts = {}
    has_emotion = False
    if emotion_column and emotion_column in df.columns:
        has_emotion = True
        emotion_counts = df[emotion_column].value_counts().to_dict()
        emotion_counts = {str(k): int(v) for k, v in emotion_counts.items()}

    # Estimate avg token length from word count
    word_counts = df[text_column].astype(str).str.split().str.len()
    avg_token_length = float(word_counts.mean()) * 1.3  # rough subword multiplier

    return FeatureMetadata(
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        num_samples=len(df),
        num_languages=len(languages),
        languages=languages,
        has_sentiment_labels=has_sentiment,
        has_emotion_labels=has_emotion,
        sentiment_label_counts=sentiment_counts,
        emotion_label_counts=emotion_counts,
        avg_token_length=round(avg_token_length, 1),
    )


# ── Full Feature Engineering Pipeline ──────────────────────────────────────


def run_feature_pipeline(
    splits: dict[str, pd.DataFrame],
    tokenizer_name: str = "FacebookAI/xlm-roberta-base",
    max_length: int = 128,
    text_column: str = "text_cleaned",
    sentiment_column: str | None = "sentiment_label",
    emotion_column: str | None = "emotion_label",
    output_dir: str | Path | None = None,
    add_text_features: bool = True,
) -> dict[str, Path]:
    """Run the full feature engineering pipeline on train/val/test splits.

    1. Compute text metadata features
    2. Compute language indicator features
    3. Tokenize with specified tokenizer
    4. Save as Arrow datasets with metadata

    Args:
        splits: Dict mapping split names to DataFrames.
        tokenizer_name: HuggingFace tokenizer identifier.
        max_length: Max sequence length.
        text_column: Column with cleaned text.
        sentiment_column: Column with sentiment labels.
        emotion_column: Column with emotion labels.
        output_dir: Output directory for features.
        add_text_features: Whether to compute text metadata features.

    Returns:
        Dict mapping split names to saved paths.
    """
    saved_paths: dict[str, Path] = {}

    for split_name, df in splits.items():
        logger.info(f"Processing {split_name} split ({len(df)} samples)...")

        # Add metadata features
        if add_text_features:
            df = compute_text_features(df, text_column)
            df = compute_language_features(df)

        # Build metadata
        metadata = build_feature_metadata(
            df, tokenizer_name, max_length,
            text_column, sentiment_column, emotion_column,
        )

        # Tokenize and create HF dataset
        dataset = create_hf_dataset(
            df, tokenizer_name, text_column,
            sentiment_column, emotion_column, max_length,
        )

        # Save
        path = save_features(dataset, split_name, output_dir, metadata)
        saved_paths[split_name] = path

    logger.info(f"Feature pipeline complete. Saved {len(saved_paths)} splits.")
    return saved_paths
