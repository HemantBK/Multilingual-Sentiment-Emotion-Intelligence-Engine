"""Cross-dataset label harmonization.

Unifies label schemas from multiple datasets into a common format:
- Sentiment: 3-class (0=negative, 1=neutral, 2=positive)
- Emotion: 6 Ekman basic emotions
- Code-switching: 3-class sentiment

Handles star ratings, binary labels, Sentiment140 encoding,
GoEmotions 27→6 Ekman mapping, and string label variations.
"""

from __future__ import annotations

import logging

import pandas as pd
import numpy as np

from src.config.dataset_registry import (
    DatasetConfig,
    EkmanEmotion,
    EMOTION_TO_SENTIMENT,
    GOEMOTIONS_TO_EKMAN,
    SentimentLabel,
)

logger = logging.getLogger(__name__)


# ── Sentiment Label Unification ─────────────────────────────────────────────


def unify_sentiment_3class(
    df: pd.DataFrame,
    label_column: str,
    label_type: str,
) -> pd.DataFrame:
    """Map dataset-specific sentiment labels to unified 3-class integers.

    Supports:
    - "3class": Labels already 0/1/2 or "negative"/"neutral"/"positive"
    - "binary": Labels 0/1 → mapped to 0/2 (no neutral)
    - "stars": Star ratings 1-5 → mapped to 0/1/2
    - "sentiment140": Labels 0/4 → mapped to 0/2

    Args:
        df: DataFrame with label column.
        label_column: Column containing source labels.
        label_type: Type of label encoding.

    Returns:
        DataFrame with a new 'sentiment_label' column (int: 0/1/2).
    """
    df = df.copy()

    if label_type == "3class":
        df["sentiment_label"] = df[label_column].apply(_map_3class_label)

    elif label_type == "binary":
        # Binary: 0=negative, 1=positive (no neutral)
        mapping = {0: SentimentLabel.NEGATIVE.value, 1: SentimentLabel.POSITIVE.value}
        df["sentiment_label"] = df[label_column].map(mapping)

    elif label_type == "stars":
        df["sentiment_label"] = df[label_column].apply(
            lambda s: SentimentLabel.from_stars(int(s)).value
        )

    elif label_type == "sentiment140":
        # Sentiment140: 0=negative, 4=positive
        mapping = {0: SentimentLabel.NEGATIVE.value, 4: SentimentLabel.POSITIVE.value}
        df["sentiment_label"] = df[label_column].map(mapping)

    else:
        raise ValueError(f"Unknown label_type for sentiment: {label_type}")

    # Drop rows where mapping failed
    null_count = df["sentiment_label"].isna().sum()
    if null_count > 0:
        logger.warning(
            f"Dropped {null_count} rows with unmappable labels "
            f"(label_type={label_type})"
        )
        df = df.dropna(subset=["sentiment_label"])

    df["sentiment_label"] = df["sentiment_label"].astype(int)
    return df


def _map_3class_label(label) -> int | None:
    """Map a 3-class label (int or string) to 0/1/2."""
    if isinstance(label, (int, np.integer)):
        if label in (0, 1, 2):
            return int(label)
        return None

    if isinstance(label, float):
        if label in (0.0, 1.0, 2.0):
            return int(label)
        return None

    if isinstance(label, str):
        try:
            return SentimentLabel.from_string(label).value
        except (KeyError, ValueError):
            return None

    return None


# ── Emotion Label Unification ───────────────────────────────────────────────


def unify_emotions_ekman6(
    df: pd.DataFrame,
    label_column: str,
    label_type: str,
) -> pd.DataFrame:
    """Map dataset-specific emotion labels to 6 Ekman emotions.

    Supports:
    - "ekman6": Already 6 Ekman labels (just standardize names)
    - "ekman27": GoEmotions 27 → 6 Ekman mapping (multi-label)

    Args:
        df: DataFrame with label column.
        label_column: Column containing source emotion labels.
        label_type: Type of label encoding.

    Returns:
        DataFrame with 'emotion_label' column (str: Ekman emotion name).
        For multi-label datasets, rows with multiple emotions are expanded.
    """
    df = df.copy()

    if label_type == "ekman6":
        valid_emotions = {e.value for e in EkmanEmotion}
        df["emotion_label"] = df[label_column].apply(
            lambda l: _normalize_ekman_label(l, valid_emotions)
        )

    elif label_type == "ekman27":
        df = _map_goemotions(df, label_column)

    else:
        raise ValueError(f"Unknown label_type for emotions: {label_type}")

    # Drop rows where mapping failed
    null_count = df["emotion_label"].isna().sum()
    if null_count > 0:
        logger.info(
            f"Dropped {null_count} rows with no valid emotion mapping "
            f"(label_type={label_type})"
        )
        df = df.dropna(subset=["emotion_label"])

    return df


def _normalize_ekman_label(label, valid: set[str]) -> str | None:
    """Normalize an Ekman emotion label string."""
    if isinstance(label, str):
        normalized = label.lower().strip()
        if normalized in valid:
            return normalized
    return None


def _map_goemotions(
    df: pd.DataFrame,
    label_column: str,
) -> pd.DataFrame:
    """Map GoEmotions multi-label indices to primary Ekman emotion.

    GoEmotions uses integer label indices. Each sample can have
    multiple labels. We take the first non-neutral Ekman mapping
    as the primary emotion.

    Args:
        df: DataFrame with GoEmotions integer label lists.
        label_column: Column with label indices.

    Returns:
        DataFrame with 'emotion_label' column.
    """
    # GoEmotions label names (simplified subset uses indices)
    go_label_names = [
        "admiration", "amusement", "anger", "annoyance", "approval",
        "caring", "confusion", "curiosity", "desire", "disappointment",
        "disapproval", "disgust", "embarrassment", "excitement", "fear",
        "gratitude", "grief", "joy", "love", "nervousness",
        "optimism", "pride", "realization", "relief", "remorse",
        "sadness", "surprise", "neutral",
    ]

    def _map_labels(label_indices) -> str | None:
        """Map a list of GoEmotions indices to primary Ekman emotion."""
        if isinstance(label_indices, (int, np.integer)):
            label_indices = [label_indices]
        elif isinstance(label_indices, (list, np.ndarray)):
            label_indices = list(label_indices)
        else:
            return None

        for idx in label_indices:
            if idx < 0 or idx >= len(go_label_names):
                continue
            go_name = go_label_names[idx]
            ekman = GOEMOTIONS_TO_EKMAN.get(go_name)
            if ekman is not None:
                return ekman.value

        return None

    df["emotion_label"] = df[label_column].apply(_map_labels)
    return df


# ── Derived Labels ──────────────────────────────────────────────────────────


def derive_sentiment_from_emotion(
    df: pd.DataFrame,
    emotion_column: str = "emotion_label",
) -> pd.DataFrame:
    """Derive sentiment labels from emotion labels.

    Uses EMOTION_TO_SENTIMENT mapping (e.g., joy→positive, anger→negative).

    Args:
        df: DataFrame with emotion labels.
        emotion_column: Column with Ekman emotion labels.

    Returns:
        DataFrame with added 'sentiment_label' column.
    """
    df = df.copy()

    def _emotion_to_sentiment(emotion: str) -> int | None:
        try:
            ekman = EkmanEmotion(emotion)
            return EMOTION_TO_SENTIMENT[ekman].value
        except (ValueError, KeyError):
            return None

    df["sentiment_label"] = df[emotion_column].apply(_emotion_to_sentiment)
    return df


# ── Unified Pipeline ───────────────────────────────────────────────────────


def unify_labels(
    df: pd.DataFrame,
    config: DatasetConfig,
) -> pd.DataFrame:
    """Unify labels for a dataset based on its registry configuration.

    Automatically selects the right mapping strategy based on
    config.task and config.label_type.

    Args:
        df: Raw DataFrame.
        config: Dataset configuration from registry.

    Returns:
        DataFrame with unified label columns.
    """
    if config.task in ("sentiment", "code_switching"):
        df = unify_sentiment_3class(df, config.label_column, config.label_type)
        logger.info(
            f"[{config.name}] Unified sentiment labels: "
            f"{df['sentiment_label'].value_counts().to_dict()}"
        )

    elif config.task == "emotion":
        df = unify_emotions_ekman6(df, config.label_column, config.label_type)
        # Also derive sentiment from emotion
        df = derive_sentiment_from_emotion(df)
        logger.info(
            f"[{config.name}] Unified emotion labels: "
            f"{df['emotion_label'].value_counts().to_dict()}"
        )

    return df


def add_language_column(
    df: pd.DataFrame,
    config: DatasetConfig,
    language_column: str = "language",
) -> pd.DataFrame:
    """Add a standardized language column if not present.

    For single-language datasets, fills the column with the language code.
    For multi-language datasets, expects the column to already exist.

    Args:
        df: DataFrame.
        config: Dataset configuration.
        language_column: Name for the language column.

    Returns:
        DataFrame with language column.
    """
    df = df.copy()

    if language_column in df.columns:
        return df

    if len(config.languages) == 1:
        df[language_column] = config.languages[0]
    else:
        logger.warning(
            f"[{config.name}] Multi-language dataset but no '{language_column}' column. "
            f"Languages: {config.languages}"
        )

    return df
