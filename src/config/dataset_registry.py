"""Central dataset registry — single source of truth for all datasets and label schemas.

Every data pipeline component references this module for dataset definitions,
label mappings, and language enums. This is the first module that must be
implemented as it defines the schemas used throughout the project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


# ── Language Enum ────────────────────────────────────────────────────────────


class Language(str, Enum):
    """Supported languages."""

    ENGLISH = "en"
    HINDI = "hi"
    SPANISH = "es"
    FRENCH = "fr"
    JAPANESE = "ja"
    HINGLISH = "hi-en"  # Hindi-English code-switching

    @classmethod
    def monolingual(cls) -> list[Language]:
        return [cls.ENGLISH, cls.HINDI, cls.SPANISH, cls.FRENCH, cls.JAPANESE]

    @classmethod
    def all_codes(cls) -> list[str]:
        return [lang.value for lang in cls]


# ── Label Schemas ────────────────────────────────────────────────────────────


class SentimentLabel(int, Enum):
    """Unified 3-class sentiment labels."""

    NEGATIVE = 0
    NEUTRAL = 1
    POSITIVE = 2

    @classmethod
    def from_string(cls, label: str) -> SentimentLabel:
        mapping = {
            "negative": cls.NEGATIVE,
            "neg": cls.NEGATIVE,
            "0": cls.NEGATIVE,
            "neutral": cls.NEUTRAL,
            "neu": cls.NEUTRAL,
            "mixed": cls.NEUTRAL,
            "1": cls.NEUTRAL,
            "positive": cls.POSITIVE,
            "pos": cls.POSITIVE,
            "2": cls.POSITIVE,
        }
        return mapping[label.lower().strip()]

    @classmethod
    def from_stars(cls, stars: int) -> SentimentLabel:
        """Map 1-5 star ratings to 3-class sentiment."""
        if stars <= 2:
            return cls.NEGATIVE
        elif stars == 3:
            return cls.NEUTRAL
        else:
            return cls.POSITIVE


class EkmanEmotion(str, Enum):
    """6 Ekman basic emotions."""

    ANGER = "anger"
    DISGUST = "disgust"
    FEAR = "fear"
    JOY = "joy"
    SADNESS = "sadness"
    SURPRISE = "surprise"


# GoEmotions 27 → 6 Ekman mapping
GOEMOTIONS_TO_EKMAN: dict[str, EkmanEmotion | None] = {
    # Joy cluster
    "joy": EkmanEmotion.JOY,
    "amusement": EkmanEmotion.JOY,
    "love": EkmanEmotion.JOY,
    "gratitude": EkmanEmotion.JOY,
    "pride": EkmanEmotion.JOY,
    "relief": EkmanEmotion.JOY,
    "optimism": EkmanEmotion.JOY,
    "excitement": EkmanEmotion.JOY,
    "admiration": EkmanEmotion.JOY,
    "approval": EkmanEmotion.JOY,
    "caring": EkmanEmotion.JOY,
    "desire": EkmanEmotion.JOY,
    # Anger cluster
    "anger": EkmanEmotion.ANGER,
    "annoyance": EkmanEmotion.ANGER,
    "disapproval": EkmanEmotion.ANGER,
    # Sadness cluster
    "sadness": EkmanEmotion.SADNESS,
    "grief": EkmanEmotion.SADNESS,
    "disappointment": EkmanEmotion.SADNESS,
    "remorse": EkmanEmotion.SADNESS,
    "embarrassment": EkmanEmotion.SADNESS,
    # Fear cluster
    "fear": EkmanEmotion.FEAR,
    "nervousness": EkmanEmotion.FEAR,
    # Disgust cluster
    "disgust": EkmanEmotion.DISGUST,
    # Surprise cluster
    "surprise": EkmanEmotion.SURPRISE,
    "realization": EkmanEmotion.SURPRISE,
    "confusion": EkmanEmotion.SURPRISE,
    "curiosity": EkmanEmotion.SURPRISE,
    # No mapping
    "neutral": None,
}

# Emotion → sentiment inference (for datasets with emotion but no sentiment)
EMOTION_TO_SENTIMENT: dict[EkmanEmotion, SentimentLabel] = {
    EkmanEmotion.JOY: SentimentLabel.POSITIVE,
    EkmanEmotion.SURPRISE: SentimentLabel.POSITIVE,
    EkmanEmotion.ANGER: SentimentLabel.NEGATIVE,
    EkmanEmotion.DISGUST: SentimentLabel.NEGATIVE,
    EkmanEmotion.FEAR: SentimentLabel.NEGATIVE,
    EkmanEmotion.SADNESS: SentimentLabel.NEGATIVE,
}


# ── Dataset Configuration ────────────────────────────────────────────────────


class DatasetSource(str, Enum):
    HUGGINGFACE = "huggingface"
    GITHUB = "github"


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for a single dataset."""

    name: str
    source: DatasetSource
    source_id: str  # HuggingFace ID or GitHub repo
    languages: list[str]
    task: str  # "sentiment", "emotion", "code_switching"
    label_column: str  # Column name containing labels
    text_column: str  # Column name containing text
    label_type: str  # "3class", "binary", "stars", "ekman6", "ekman27", "plutchik8"
    priority: int  # 1=must-have, 2=important, 3=nice-to-have, 4=optional
    subset: str | None = None  # HuggingFace subset name
    split_mapping: dict[str, str] | None = None  # Map split names if non-standard
    max_samples: int | None = None  # Cap for very large datasets
    notes: str = ""
    extra_columns: list[str] = field(default_factory=list)  # Additional columns to keep


# ── Dataset Registry ─────────────────────────────────────────────────────────

SENTIMENT_DATASETS: list[DatasetConfig] = [
    DatasetConfig(
        name="multilingual_sentiments",
        source=DatasetSource.HUGGINGFACE,
        source_id="tyqiangz/multilingual-sentiments",
        languages=["en", "hi", "es", "fr", "ja"],
        task="sentiment",
        label_column="label",
        text_column="text",
        label_type="3class",
        priority=1,
        notes="Core multilingual base. 296K examples across all 5 languages.",
    ),
    DatasetConfig(
        name="tweet_sentiment_multi",
        source=DatasetSource.HUGGINGFACE,
        source_id="cardiffnlp/tweet_sentiment_multilingual",
        languages=["en", "hi", "es", "fr"],
        task="sentiment",
        label_column="label",
        text_column="text",
        label_type="3class",
        priority=2,
        notes="24.3K Twitter-domain sentiment. Labels: 0=neg, 1=neu, 2=pos.",
    ),
    DatasetConfig(
        name="sentiment140",
        source=DatasetSource.HUGGINGFACE,
        source_id="stanfordnlp/sentiment140",
        languages=["en"],
        task="sentiment",
        label_column="sentiment",
        text_column="text",
        label_type="binary",
        priority=3,
        max_samples=200_000,  # Cap at 200K to avoid dominating the dataset
        notes="1.6M English tweets. Binary: 0=neg, 4=pos. We sample 200K.",
    ),
    DatasetConfig(
        name="indic_sentiment",
        source=DatasetSource.HUGGINGFACE,
        source_id="ai4bharat/IndicSentiment",
        languages=["hi"],
        task="sentiment",
        label_column="LABEL",
        text_column="INDIC REVIEW",
        label_type="3class",
        subset="hi",
        priority=3,
        notes="5K+ Hindi product reviews.",
    ),
    DatasetConfig(
        name="allocine",
        source=DatasetSource.HUGGINGFACE,
        source_id="allocine",
        languages=["fr"],
        task="sentiment",
        label_column="label",
        text_column="review",
        label_type="binary",
        priority=3,
        max_samples=50_000,  # Sample from 200K
        notes="200K French movie reviews. Binary: 0=neg, 1=pos.",
    ),
    DatasetConfig(
        name="wrime",
        source=DatasetSource.HUGGINGFACE,
        source_id="shunk031/wrime",
        languages=["ja"],
        task="sentiment",
        label_column="avg_readers.sentiment",
        text_column="sentence",
        label_type="3class",
        subset="ver2",
        priority=2,
        notes="35-43K Japanese microblog. Also has 8 Plutchik emotions.",
        extra_columns=[
            "avg_readers.joy",
            "avg_readers.sadness",
            "avg_readers.anticipation",
            "avg_readers.surprise",
            "avg_readers.anger",
            "avg_readers.fear",
            "avg_readers.disgust",
            "avg_readers.trust",
        ],
    ),
]

EMOTION_DATASETS: list[DatasetConfig] = [
    DatasetConfig(
        name="go_emotions",
        source=DatasetSource.HUGGINGFACE,
        source_id="google-research-datasets/go_emotions",
        languages=["en"],
        task="emotion",
        label_column="labels",
        text_column="text",
        label_type="ekman27",
        subset="simplified",
        priority=1,
        notes="58K Reddit comments, 27 emotions. Map to 6 Ekman.",
    ),
    DatasetConfig(
        name="brighter",
        source=DatasetSource.HUGGINGFACE,
        source_id="brighter-dataset/BRIGHTER-emotion-categories",
        languages=["en", "es", "fr", "hi"],
        task="emotion",
        label_column="emotions",
        text_column="text",
        label_type="ekman6",
        priority=1,
        notes="~100K across 28 languages, 6 Ekman emotions. SemEval-2025.",
    ),
]

CODE_SWITCHING_DATASETS: list[DatasetConfig] = [
    DatasetConfig(
        name="sentimix",
        source=DatasetSource.HUGGINGFACE,
        source_id="RTT1/SentiMix",
        languages=["hi-en"],
        task="code_switching",
        label_column="label",
        text_column="text",
        label_type="3class",
        priority=1,
        notes="~20K Hinglish tweets. SemEval-2020 Task 9.",
    ),
    DatasetConfig(
        name="sail_2017",
        source=DatasetSource.GITHUB,
        source_id="brajagopalcse/SAIL_CodeMixed-ICON-2017",
        languages=["hi-en"],
        task="code_switching",
        label_column="label",
        text_column="text",
        label_type="3class",
        priority=2,
        notes="~18K Hinglish tweets. ICON 2017.",
    ),
    DatasetConfig(
        name="gluecos",
        source=DatasetSource.GITHUB,
        source_id="microsoft/GLUECoS",
        languages=["hi-en"],
        task="code_switching",
        label_column="label",
        text_column="text",
        label_type="3class",
        priority=3,
        notes="Multi-task benchmark. Use download_data.sh for sentiment subset.",
    ),
]

ALL_DATASETS: list[DatasetConfig] = (
    SENTIMENT_DATASETS + EMOTION_DATASETS + CODE_SWITCHING_DATASETS
)


def get_datasets_by_task(task: str) -> list[DatasetConfig]:
    """Get all datasets for a given task."""
    return [d for d in ALL_DATASETS if d.task == task]


def get_datasets_by_language(language: str) -> list[DatasetConfig]:
    """Get all datasets covering a given language."""
    return [d for d in ALL_DATASETS if language in d.languages]


def get_datasets_by_priority(max_priority: int = 2) -> list[DatasetConfig]:
    """Get datasets up to a given priority level (1=highest)."""
    return [d for d in ALL_DATASETS if d.priority <= max_priority]


def get_huggingface_datasets() -> list[DatasetConfig]:
    """Get only HuggingFace-hosted datasets (can be loaded with load_dataset)."""
    return [d for d in ALL_DATASETS if d.source == DatasetSource.HUGGINGFACE]
