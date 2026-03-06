"""Tests for EDA analysis functions."""

import pandas as pd
import pytest

from src.eda.analysis import (
    class_imbalance_ratio,
    compare_label_distributions,
    compute_quality_score,
    compute_text_stats,
    emoji_frequency,
    find_exact_duplicates,
    find_near_duplicates_sample,
    imbalance_per_language,
    label_distribution,
    special_char_analysis,
)


@pytest.fixture
def sample_df():
    """Create a sample DataFrame for testing."""
    return pd.DataFrame({
        "text": [
            "I love this movie!",
            "This is terrible.",
            "It was okay, nothing special.",
            "Amazing product, highly recommend!",
            "Worst experience ever.",
            "The weather is nice today.",
            "I really enjoyed the show!",
            "Not great, not terrible.",
            "Fantastic work!",
            "This is awful.",
        ],
        "label": [
            "positive", "negative", "neutral", "positive", "negative",
            "neutral", "positive", "neutral", "positive", "negative",
        ],
        "language": [
            "en", "en", "en", "en", "en",
            "fr", "fr", "fr", "fr", "fr",
        ],
    })


class TestComputeTextStats:
    def test_basic_stats(self, sample_df):
        stats = compute_text_stats(sample_df["text"])
        assert stats.count == 10
        assert stats.char_length["mean"] > 0
        assert stats.word_count["mean"] > 0
        assert stats.empty_count == 0

    def test_empty_series(self):
        stats = compute_text_stats(pd.Series([], dtype=str))
        assert stats.count == 0

    def test_detects_urls(self):
        texts = pd.Series(["Check https://example.com out", "No url here"])
        stats = compute_text_stats(texts)
        assert stats.url_count_total == 1

    def test_detects_mentions(self):
        texts = pd.Series(["Hello @user1 and @user2", "No mentions"])
        stats = compute_text_stats(texts)
        assert stats.mention_count_total == 2

    def test_detects_emojis(self):
        texts = pd.Series(["Love it! \U0001f600\U0001f600", "Plain text"])
        stats = compute_text_stats(texts)
        assert stats.emoji_count_total >= 1


class TestLabelDistribution:
    def test_overall_distribution(self, sample_df):
        dist = label_distribution(sample_df, "label")
        assert len(dist) == 3  # positive, negative, neutral
        assert "count" in dist.columns
        assert "percentage" in dist.columns
        assert dist["count"].sum() == 10

    def test_grouped_distribution(self, sample_df):
        dist = label_distribution(sample_df, "label", group_by="language")
        assert "language" in dist.columns
        assert len(dist) > 3  # Multiple rows for multiple languages


class TestClassImbalance:
    def test_imbalance_ratio(self, sample_df):
        metrics = class_imbalance_ratio(sample_df, "label")
        assert metrics["imbalance_ratio"] > 0
        assert "majority_class" in metrics
        assert "minority_class" in metrics
        assert 0 < metrics["majority_fraction"] <= 1.0
        assert sum(metrics["class_fractions"].values()) == pytest.approx(1.0, abs=0.01)

    def test_balanced_dataset(self):
        df = pd.DataFrame({"label": ["a", "b", "c"] * 10})
        metrics = class_imbalance_ratio(df, "label")
        assert metrics["imbalance_ratio"] == pytest.approx(1.0)

    def test_imbalance_per_language(self, sample_df):
        result = imbalance_per_language(sample_df, "label", "language")
        assert len(result) == 2  # en, fr
        assert "imbalance_ratio" in result.columns
        assert "sample_count" in result.columns


class TestDuplicateDetection:
    def test_no_duplicates(self):
        texts = pd.Series(["a", "b", "c", "d"])
        result = find_exact_duplicates(texts)
        assert result["duplicates"] == 0
        assert result["duplicate_percentage"] == 0.0

    def test_with_duplicates(self):
        texts = pd.Series(["hello", "world", "hello", "foo", "world"])
        result = find_exact_duplicates(texts)
        assert result["duplicates"] == 2
        assert result["unique"] == 3
        assert result["total"] == 5

    def test_near_duplicates(self, sample_df):
        result = find_near_duplicates_sample(sample_df["text"], sample_size=10)
        assert "estimated_dupe_rate" in result
        assert "sample_size" in result


class TestEmojiFrequency:
    def test_with_emojis(self):
        texts = pd.Series(["\U0001f600 great", "\U0001f600\U0001f600 love it", "plain"])
        result = emoji_frequency(texts, top_n=5)
        assert len(result) > 0
        assert result[0][1] >= 1  # Most common emoji appears at least once

    def test_no_emojis(self):
        texts = pd.Series(["plain text", "nothing special"])
        result = emoji_frequency(texts)
        assert len(result) == 0


class TestSpecialCharAnalysis:
    def test_basic_analysis(self):
        texts = pd.Series(["Hello World! 123"])
        result = special_char_analysis(texts)
        assert result["letters"] > 0
        assert result["numbers"] > 0
        assert result["punctuation"] > 0


class TestCompareLabelDistributions:
    def test_comparison(self):
        ds1 = pd.DataFrame({"label": ["pos", "neg", "pos", "neu"]})
        ds2 = pd.DataFrame({"label": ["pos", "pos", "pos", "neg"]})

        result = compare_label_distributions({"ds1": ds1, "ds2": ds2}, "label")
        assert len(result) == 2
        assert "dataset" in result.columns
        assert "total_samples" in result.columns


class TestQualityScore:
    def test_normal_dataset(self, sample_df):
        score = compute_quality_score(
            sample_df, "text", "label",
            valid_labels={"positive", "negative", "neutral"},
        )
        assert 0 <= score.completeness <= 1
        assert 0 <= score.label_consistency <= 1
        assert 0 <= score.text_quality <= 1
        assert 0 <= score.overall_score <= 1

    def test_empty_dataset(self):
        df = pd.DataFrame({"text": [], "label": []})
        score = compute_quality_score(df, "text", "label")
        assert score.total_samples == 0
        # language_purity defaults to 1.0, so overall won't be exactly 0
        assert score.completeness == 0
        assert score.label_consistency == 0

    def test_with_nulls(self):
        df = pd.DataFrame({
            "text": ["hello", None, "world", "test"],
            "label": ["pos", "neg", None, "pos"],
        })
        score = compute_quality_score(df, "text", "label")
        assert score.completeness < 1.0  # Has null text
