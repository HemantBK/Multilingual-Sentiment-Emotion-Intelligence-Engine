"""Tests for feature store and tokenizer utilities."""

import pandas as pd
import numpy as np
import pytest

from src.data.feature_store import (
    FeatureMetadata,
    compute_class_weights,
    compute_language_features,
    compute_text_features,
    build_feature_metadata,
)


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_df():
    """Sample DataFrame with cleaned text and labels."""
    return pd.DataFrame({
        "text_cleaned": [
            "I love this product so much!",
            "This is terrible and awful.",
            "It was okay, nothing special really.",
            "Amazing experience, highly recommend it today!",
            "Worst thing I have ever seen.",
            "Le temps est beau aujourd'hui dehors.",
        ],
        "sentiment_label": [2, 0, 1, 2, 0, 1],
        "emotion_label": ["joy", "anger", "surprise", "joy", "disgust", "joy"],
        "language": ["en", "en", "en", "en", "en", "fr"],
    })


# ── Text Features ──────────────────────────────────────────────────────────


class TestComputeTextFeatures:
    def test_adds_expected_columns(self, sample_df):
        result = compute_text_features(sample_df)
        expected_cols = [
            "char_count", "word_count", "avg_word_length",
            "has_url", "has_mention", "exclamation_count",
            "question_count", "uppercase_ratio",
        ]
        for col in expected_cols:
            assert col in result.columns

    def test_char_count(self, sample_df):
        result = compute_text_features(sample_df)
        assert result["char_count"].iloc[0] == len("I love this product so much!")

    def test_word_count(self, sample_df):
        result = compute_text_features(sample_df)
        assert result["word_count"].iloc[0] == 6  # "I love this product so much!"

    def test_exclamation_count(self, sample_df):
        result = compute_text_features(sample_df)
        assert result["exclamation_count"].iloc[0] == 1
        assert result["exclamation_count"].iloc[1] == 0

    def test_url_detection(self):
        df = pd.DataFrame({"text_cleaned": ["Check [URL] now", "No link here"]})
        result = compute_text_features(df)
        assert result["has_url"].iloc[0] == 1
        assert result["has_url"].iloc[1] == 0

    def test_mention_detection(self):
        df = pd.DataFrame({"text_cleaned": ["Hey [USER] hello", "No mention"]})
        result = compute_text_features(df)
        assert result["has_mention"].iloc[0] == 1
        assert result["has_mention"].iloc[1] == 0

    def test_uppercase_ratio(self):
        df = pd.DataFrame({"text_cleaned": ["HELLO world", "hello world"]})
        result = compute_text_features(df)
        assert result["uppercase_ratio"].iloc[0] > 0.4
        assert result["uppercase_ratio"].iloc[1] == 0.0


class TestComputeLanguageFeatures:
    def test_adds_language_indicators(self, sample_df):
        result = compute_language_features(sample_df)
        assert "lang_en" in result.columns
        assert "lang_fr" in result.columns
        assert "lang_hi" in result.columns
        assert "lang_hi_en" in result.columns

    def test_correct_values(self, sample_df):
        result = compute_language_features(sample_df)
        # First 5 rows are English
        assert result["lang_en"].iloc[0] == 1
        assert result["lang_fr"].iloc[0] == 0
        # Last row is French
        assert result["lang_fr"].iloc[5] == 1
        assert result["lang_en"].iloc[5] == 0

    def test_no_language_column(self):
        df = pd.DataFrame({"text_cleaned": ["hello"]})
        result = compute_language_features(df)
        # Should return unchanged
        assert "lang_en" not in result.columns


# ── Class Weights ──────────────────────────────────────────────────────────


class TestComputeClassWeights:
    def test_balanced_weights(self):
        labels = pd.Series([0, 1, 2] * 10)
        weights = compute_class_weights(labels, num_classes=3)
        # Balanced: all weights ~1.0
        for w in weights.values():
            assert abs(w - 1.0) < 0.01

    def test_imbalanced_weights(self):
        labels = pd.Series([0] * 100 + [1] * 10 + [2] * 10)
        weights = compute_class_weights(labels, num_classes=3)
        # Class 0 is majority → lower weight
        assert weights[0] < weights[1]
        assert weights[0] < weights[2]

    def test_inferred_num_classes(self):
        labels = pd.Series([0, 1, 0, 1])
        weights = compute_class_weights(labels)
        assert len(weights) == 2


# ── Feature Metadata ───────────────────────────────────────────────────────


class TestFeatureMetadata:
    def test_to_dict_and_back(self):
        meta = FeatureMetadata(
            tokenizer_name="test-tokenizer",
            max_length=128,
            num_samples=100,
            num_languages=3,
            languages=["en", "fr", "hi"],
            has_sentiment_labels=True,
            sentiment_label_counts={0: 30, 1: 40, 2: 30},
        )
        d = meta.to_dict()
        restored = FeatureMetadata.from_dict(d)
        assert restored.tokenizer_name == "test-tokenizer"
        assert restored.num_samples == 100
        assert restored.languages == ["en", "fr", "hi"]

    def test_save_and_load(self, tmp_path):
        meta = FeatureMetadata(
            tokenizer_name="test",
            max_length=128,
            num_samples=50,
            num_languages=2,
            languages=["en", "fr"],
        )
        path = tmp_path / "metadata.json"
        meta.save(path)
        loaded = FeatureMetadata.load(path)
        assert loaded.num_samples == 50
        assert loaded.languages == ["en", "fr"]


class TestBuildFeatureMetadata:
    def test_builds_from_df(self, sample_df):
        meta = build_feature_metadata(
            sample_df,
            tokenizer_name="FacebookAI/xlm-roberta-base",
            max_length=128,
        )
        assert meta.num_samples == 6
        assert meta.num_languages == 2
        assert "en" in meta.languages
        assert "fr" in meta.languages
        assert meta.has_sentiment_labels is True
        assert meta.has_emotion_labels is True

    def test_no_labels(self):
        df = pd.DataFrame({
            "text_cleaned": ["hello", "world"],
            "language": ["en", "en"],
        })
        meta = build_feature_metadata(
            df,
            tokenizer_name="test",
            max_length=128,
            sentiment_column=None,
            emotion_column=None,
        )
        assert meta.has_sentiment_labels is False
        assert meta.has_emotion_labels is False


# ── Tests requiring torch ──────────────────────────────────────────────────

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")


@requires_torch
class TestMultiTaskDataset:
    def test_basic_creation(self):
        from src.data.tokenizer_utils import MultiTaskDataset

        ds = MultiTaskDataset(
            input_ids=[[1, 2, 3], [4, 5, 6]],
            attention_mask=[[1, 1, 1], [1, 1, 0]],
            sentiment_labels=[0, 1],
            emotion_labels=[2, 3],
        )
        assert len(ds) == 2

    def test_getitem_returns_tensors(self):
        from src.data.tokenizer_utils import MultiTaskDataset

        ds = MultiTaskDataset(
            input_ids=[[1, 2, 3]],
            attention_mask=[[1, 1, 1]],
            sentiment_labels=[1],
        )
        item = ds[0]
        assert isinstance(item["input_ids"], torch.Tensor)
        assert isinstance(item["sentiment_labels"], torch.Tensor)
        assert item["input_ids"].dtype == torch.long

    def test_missing_labels_default_to_minus_one(self):
        from src.data.tokenizer_utils import MultiTaskDataset

        ds = MultiTaskDataset(
            input_ids=[[1, 2, 3]],
            attention_mask=[[1, 1, 1]],
        )
        item = ds[0]
        assert item["sentiment_labels"].item() == -1
        assert item["emotion_labels"].item() == -1


@requires_torch
class TestMultiTaskCollator:
    def test_collation(self):
        from src.data.tokenizer_utils import MultiTaskDataset, MultiTaskCollator

        ds = MultiTaskDataset(
            input_ids=[[1, 2, 3], [4, 5, 6]],
            attention_mask=[[1, 1, 1], [1, 1, 0]],
            sentiment_labels=[0, 2],
            emotion_labels=[1, -1],
        )
        collator = MultiTaskCollator()
        batch = collator([ds[0], ds[1]])

        assert batch["input_ids"].shape == (2, 3)
        assert batch["attention_mask"].shape == (2, 3)
        assert batch["sentiment_labels"].shape == (2,)
        assert batch["emotion_labels"].shape == (2,)

    def test_sentiment_mask(self):
        from src.data.tokenizer_utils import MultiTaskDataset, MultiTaskCollator

        ds = MultiTaskDataset(
            input_ids=[[1, 2], [3, 4]],
            attention_mask=[[1, 1], [1, 1]],
            sentiment_labels=[0, -1],  # Second has no sentiment label
        )
        collator = MultiTaskCollator()
        batch = collator([ds[0], ds[1]])

        assert batch["sentiment_mask"][0].item() is True
        assert batch["sentiment_mask"][1].item() is False

    def test_emotion_mask(self):
        from src.data.tokenizer_utils import MultiTaskDataset, MultiTaskCollator

        ds = MultiTaskDataset(
            input_ids=[[1, 2], [3, 4]],
            attention_mask=[[1, 1], [1, 1]],
            emotion_labels=[3, -1],
        )
        collator = MultiTaskCollator()
        batch = collator([ds[0], ds[1]])

        assert batch["emotion_mask"][0].item() is True
        assert batch["emotion_mask"][1].item() is False


@requires_torch
class TestGetLabelWeightsTensor:
    def test_basic(self):
        from src.data.tokenizer_utils import get_label_weights_tensor

        weights = get_label_weights_tensor({0: 1.5, 1: 0.8, 2: 1.2}, num_classes=3)
        assert weights.shape == (3,)
        assert weights[0].item() == pytest.approx(1.5)
        assert weights[1].item() == pytest.approx(0.8)

    def test_missing_class_defaults_to_one(self):
        from src.data.tokenizer_utils import get_label_weights_tensor

        weights = get_label_weights_tensor({0: 2.0}, num_classes=3)
        assert weights[0].item() == pytest.approx(2.0)
        assert weights[1].item() == pytest.approx(1.0)
        assert weights[2].item() == pytest.approx(1.0)

    def test_out_of_range_ignored(self):
        from src.data.tokenizer_utils import get_label_weights_tensor

        weights = get_label_weights_tensor({0: 1.5, 99: 3.0}, num_classes=3)
        assert weights.shape == (3,)
