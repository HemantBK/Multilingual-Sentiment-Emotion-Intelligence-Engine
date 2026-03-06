"""Tests for stratified train/val/test splitting."""

import pandas as pd
import numpy as np
import pytest

from src.data.splits import (
    SplitConfig,
    SplitResult,
    create_stratify_key,
    load_splits,
    save_splits,
    stratified_split,
)


@pytest.fixture
def sample_df():
    """Create a sample DataFrame with sentiment labels and languages."""
    np.random.seed(42)
    n = 300
    return pd.DataFrame({
        "text_cleaned": [f"Sample text number {i} with enough words" for i in range(n)],
        "sentiment_label": np.random.choice([0, 1, 2], size=n),
        "language": np.random.choice(["en", "fr", "hi"], size=n),
    })


class TestSplitConfig:
    def test_default_ratios(self):
        config = SplitConfig()
        assert config.train_ratio == 0.8
        assert config.val_ratio == 0.1
        assert config.test_ratio == 0.1

    def test_invalid_ratios(self):
        with pytest.raises(ValueError, match="must sum to 1.0"):
            SplitConfig(train_ratio=0.5, val_ratio=0.5, test_ratio=0.5)

    def test_custom_ratios(self):
        config = SplitConfig(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        assert abs(config.train_ratio + config.val_ratio + config.test_ratio - 1.0) < 0.001


class TestCreateStratifyKey:
    def test_single_column(self):
        df = pd.DataFrame({"label": [0, 1, 2]})
        key = create_stratify_key(df, ["label"])
        assert len(key) == 3

    def test_multiple_columns(self):
        # Need >= 2 of each combo to avoid rare_combo grouping
        df = pd.DataFrame({
            "label": [0, 0, 1, 1],
            "lang": ["en", "en", "fr", "fr"],
        })
        key = create_stratify_key(df, ["label", "lang"])
        assert key.iloc[0] == "0_en"
        assert key.iloc[2] == "1_fr"

    def test_missing_column(self):
        df = pd.DataFrame({"label": [0, 1]})
        key = create_stratify_key(df, ["nonexistent"])
        assert all(key == "all")

    def test_rare_combos_grouped(self):
        df = pd.DataFrame({
            "label": [0, 0, 0, 0, 1],
            "lang": ["en", "en", "en", "en", "fr"],
        })
        key = create_stratify_key(df, ["label", "lang"])
        # "1_fr" only appears once, should be grouped as "rare_combo"
        assert "rare_combo" in key.values


class TestStratifiedSplit:
    def test_basic_split(self, sample_df):
        result = stratified_split(sample_df)
        assert isinstance(result, SplitResult)
        assert len(result.train) + len(result.val) + len(result.test) == len(sample_df)

    def test_split_ratios(self, sample_df):
        config = SplitConfig(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)
        result = stratified_split(sample_df, config)

        total = len(sample_df)
        assert abs(len(result.train) / total - 0.8) < 0.05
        assert abs(len(result.val) / total - 0.1) < 0.05
        assert abs(len(result.test) / total - 0.1) < 0.05

    def test_stratified_by_label(self, sample_df):
        config = SplitConfig(stratify_columns=["sentiment_label"])
        result = stratified_split(sample_df, config)

        # Check label proportions are roughly similar
        train_dist = result.train["sentiment_label"].value_counts(normalize=True)
        test_dist = result.test["sentiment_label"].value_counts(normalize=True)

        for label in train_dist.index:
            if label in test_dist.index:
                assert abs(train_dist[label] - test_dist[label]) < 0.15

    def test_stratified_by_label_and_language(self, sample_df):
        config = SplitConfig(stratify_columns=["sentiment_label", "language"])
        result = stratified_split(sample_df, config)
        assert len(result.train) > 0
        assert len(result.test) > 0

    def test_no_leakage(self, sample_df):
        result = stratified_split(sample_df)
        train_texts = set(result.train["text_cleaned"])
        val_texts = set(result.val["text_cleaned"])
        test_texts = set(result.test["text_cleaned"])

        assert len(train_texts & val_texts) == 0
        assert len(train_texts & test_texts) == 0
        assert len(val_texts & test_texts) == 0

    def test_stats_populated(self, sample_df):
        result = stratified_split(sample_df)
        assert "total" in result.stats
        assert "train" in result.stats
        assert "val" in result.stats
        assert "test" in result.stats
        assert result.stats["total"] == len(sample_df)

    def test_reproducible_with_seed(self, sample_df):
        config = SplitConfig(seed=42)
        result1 = stratified_split(sample_df, config)
        result2 = stratified_split(sample_df, config)

        assert list(result1.train["text_cleaned"]) == list(result2.train["text_cleaned"])

    def test_small_dataset(self):
        df = pd.DataFrame({
            "text_cleaned": [f"text {i}" for i in range(20)],
            "sentiment_label": [0, 1, 2, 0, 1] * 4,
        })
        result = stratified_split(df)
        assert len(result.train) + len(result.val) + len(result.test) == 20

    def test_as_dict(self, sample_df):
        result = stratified_split(sample_df)
        d = result.as_dict()
        assert set(d.keys()) == {"train", "val", "test"}


class TestSaveLoadSplits:
    def test_save_and_load(self, sample_df, tmp_path):
        result = stratified_split(sample_df)
        paths = save_splits(result, output_dir=tmp_path)

        assert "train" in paths
        assert "val" in paths
        assert "test" in paths
        assert "stats" in paths

        loaded = load_splits(tmp_path)
        assert len(loaded["train"]) == len(result.train)
        assert len(loaded["val"]) == len(result.val)
        assert len(loaded["test"]) == len(result.test)

    def test_load_missing_dir(self, tmp_path):
        loaded = load_splits(tmp_path / "nonexistent")
        assert len(loaded) == 0
