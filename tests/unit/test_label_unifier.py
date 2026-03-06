"""Tests for cross-dataset label harmonization."""

import pandas as pd
import numpy as np
import pytest

from src.config.dataset_registry import (
    DatasetConfig,
    DatasetSource,
    EkmanEmotion,
    SentimentLabel,
)
from src.data.label_unifier import (
    add_language_column,
    derive_sentiment_from_emotion,
    unify_emotions_ekman6,
    unify_labels,
    unify_sentiment_3class,
)


class TestUnifySentiment3Class:
    def test_3class_int_labels(self):
        df = pd.DataFrame({"label": [0, 1, 2, 0, 2]})
        result = unify_sentiment_3class(df, "label", "3class")
        assert list(result["sentiment_label"]) == [0, 1, 2, 0, 2]

    def test_3class_string_labels(self):
        df = pd.DataFrame({"label": ["positive", "negative", "neutral"]})
        result = unify_sentiment_3class(df, "label", "3class")
        assert list(result["sentiment_label"]) == [2, 0, 1]

    def test_3class_short_strings(self):
        df = pd.DataFrame({"label": ["pos", "neg", "neu"]})
        result = unify_sentiment_3class(df, "label", "3class")
        assert list(result["sentiment_label"]) == [2, 0, 1]

    def test_binary_labels(self):
        df = pd.DataFrame({"label": [0, 1, 0, 1]})
        result = unify_sentiment_3class(df, "label", "binary")
        assert list(result["sentiment_label"]) == [0, 2, 0, 2]

    def test_sentiment140_labels(self):
        df = pd.DataFrame({"sentiment": [0, 4, 0, 4]})
        result = unify_sentiment_3class(df, "sentiment", "sentiment140")
        assert list(result["sentiment_label"]) == [0, 2, 0, 2]

    def test_star_ratings(self):
        df = pd.DataFrame({"stars": [1, 2, 3, 4, 5]})
        result = unify_sentiment_3class(df, "stars", "stars")
        assert list(result["sentiment_label"]) == [0, 0, 1, 2, 2]

    def test_drops_unmappable(self):
        df = pd.DataFrame({"label": [0, 1, "invalid_label", 2]})
        result = unify_sentiment_3class(df, "label", "3class")
        assert len(result) == 3  # "invalid_label" dropped

    def test_invalid_label_type(self):
        df = pd.DataFrame({"label": [0, 1]})
        with pytest.raises(ValueError, match="Unknown label_type"):
            unify_sentiment_3class(df, "label", "unknown_type")


class TestUnifyEmotionsEkman6:
    def test_ekman6_string_labels(self):
        df = pd.DataFrame({"emotion": ["joy", "anger", "sadness", "fear"]})
        result = unify_emotions_ekman6(df, "emotion", "ekman6")
        assert list(result["emotion_label"]) == ["joy", "anger", "sadness", "fear"]

    def test_ekman6_case_insensitive(self):
        df = pd.DataFrame({"emotion": ["Joy", "ANGER"]})
        result = unify_emotions_ekman6(df, "emotion", "ekman6")
        assert list(result["emotion_label"]) == ["joy", "anger"]

    def test_ekman6_drops_invalid(self):
        df = pd.DataFrame({"emotion": ["joy", "not_an_emotion"]})
        result = unify_emotions_ekman6(df, "emotion", "ekman6")
        assert len(result) == 1
        assert result["emotion_label"].iloc[0] == "joy"

    def test_ekman27_goemotions(self):
        # GoEmotions uses integer label indices
        df = pd.DataFrame({
            "labels": [
                [17],  # joy -> joy
                [2],   # anger -> anger
                [25],  # sadness -> sadness
                [26],  # surprise -> surprise
            ]
        })
        result = unify_emotions_ekman6(df, "labels", "ekman27")
        assert result["emotion_label"].iloc[0] == "joy"
        assert result["emotion_label"].iloc[1] == "anger"
        assert result["emotion_label"].iloc[2] == "sadness"
        assert result["emotion_label"].iloc[3] == "surprise"

    def test_ekman27_neutral_dropped(self):
        # Index 27 = neutral, maps to None
        df = pd.DataFrame({"labels": [[27]]})
        result = unify_emotions_ekman6(df, "labels", "ekman27")
        assert len(result) == 0

    def test_ekman27_single_int(self):
        # Some entries might be a single int instead of a list
        df = pd.DataFrame({"labels": [17, 2]})
        result = unify_emotions_ekman6(df, "labels", "ekman27")
        assert len(result) == 2

    def test_invalid_label_type(self):
        df = pd.DataFrame({"emotion": ["joy"]})
        with pytest.raises(ValueError, match="Unknown label_type"):
            unify_emotions_ekman6(df, "emotion", "unknown_type")


class TestDeriveSentimentFromEmotion:
    def test_positive_emotions(self):
        df = pd.DataFrame({"emotion_label": ["joy", "surprise"]})
        result = derive_sentiment_from_emotion(df)
        assert list(result["sentiment_label"]) == [
            SentimentLabel.POSITIVE.value,
            SentimentLabel.POSITIVE.value,
        ]

    def test_negative_emotions(self):
        df = pd.DataFrame({"emotion_label": ["anger", "sadness", "fear", "disgust"]})
        result = derive_sentiment_from_emotion(df)
        assert all(l == SentimentLabel.NEGATIVE.value for l in result["sentiment_label"])

    def test_invalid_emotion(self):
        df = pd.DataFrame({"emotion_label": ["not_emotion"]})
        result = derive_sentiment_from_emotion(df)
        assert result["sentiment_label"].isna().sum() == 1


class TestUnifyLabels:
    def test_sentiment_task(self):
        config = DatasetConfig(
            name="test", source=DatasetSource.HUGGINGFACE,
            source_id="test/test", languages=["en"],
            task="sentiment", label_column="label",
            text_column="text", label_type="3class", priority=1,
        )
        df = pd.DataFrame({"text": ["hello"], "label": [2]})
        result = unify_labels(df, config)
        assert "sentiment_label" in result.columns
        assert result["sentiment_label"].iloc[0] == 2

    def test_emotion_task(self):
        config = DatasetConfig(
            name="test", source=DatasetSource.HUGGINGFACE,
            source_id="test/test", languages=["en"],
            task="emotion", label_column="emotion",
            text_column="text", label_type="ekman6", priority=1,
        )
        df = pd.DataFrame({"text": ["hello"], "emotion": ["joy"]})
        result = unify_labels(df, config)
        assert "emotion_label" in result.columns
        assert "sentiment_label" in result.columns  # Derived

    def test_code_switching_task(self):
        config = DatasetConfig(
            name="test", source=DatasetSource.HUGGINGFACE,
            source_id="test/test", languages=["hi-en"],
            task="code_switching", label_column="label",
            text_column="text", label_type="3class", priority=1,
        )
        df = pd.DataFrame({"text": ["hello"], "label": [0]})
        result = unify_labels(df, config)
        assert "sentiment_label" in result.columns


class TestAddLanguageColumn:
    def test_single_language(self):
        config = DatasetConfig(
            name="test", source=DatasetSource.HUGGINGFACE,
            source_id="test/test", languages=["fr"],
            task="sentiment", label_column="label",
            text_column="text", label_type="3class", priority=1,
        )
        df = pd.DataFrame({"text": ["bonjour", "salut"]})
        result = add_language_column(df, config)
        assert "language" in result.columns
        assert all(result["language"] == "fr")

    def test_existing_column_preserved(self):
        config = DatasetConfig(
            name="test", source=DatasetSource.HUGGINGFACE,
            source_id="test/test", languages=["en", "fr"],
            task="sentiment", label_column="label",
            text_column="text", label_type="3class", priority=1,
        )
        df = pd.DataFrame({"text": ["hi", "bonjour"], "language": ["en", "fr"]})
        result = add_language_column(df, config)
        assert list(result["language"]) == ["en", "fr"]
