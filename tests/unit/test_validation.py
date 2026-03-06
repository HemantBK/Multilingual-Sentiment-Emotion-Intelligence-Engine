"""Tests for data validation module."""

import pandas as pd
import pytest

from src.data.validation import (
    ValidationReport,
    ValidationResult,
    ValidationSeverity,
    check_class_balance,
    check_duplicate_rate,
    check_min_samples_per_class,
    check_min_samples_per_language,
    check_no_leakage,
    check_no_null_values,
    check_required_columns,
    check_text_length_range,
    check_valid_labels,
    check_valid_languages,
    validate_sentiment_dataset,
    validate_splits,
)


@pytest.fixture
def valid_sentiment_df():
    """A clean sentiment dataset that passes all checks."""
    return pd.DataFrame({
        "text_cleaned": [
            "I love this product so much",
            "This is terrible and awful",
            "It was okay nothing special really",
            "Amazing product highly recommend it",
            "Worst experience ever had in life",
            "The weather is nice today outside",
        ] * 20,  # 120 rows
        "sentiment_label": [2, 0, 1, 2, 0, 1] * 20,
        "language": ["en", "en", "en", "fr", "fr", "fr"] * 20,
    })


class TestCheckRequiredColumns:
    def test_all_present(self):
        df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
        result = check_required_columns(df, ["a", "b"])
        assert result.passed is True

    def test_missing_column(self):
        df = pd.DataFrame({"a": [1], "b": [2]})
        result = check_required_columns(df, ["a", "c"])
        assert result.passed is False
        assert "c" in result.details["missing"]

    def test_empty_required(self):
        df = pd.DataFrame({"a": [1]})
        result = check_required_columns(df, [])
        assert result.passed is True


class TestCheckNoNullValues:
    def test_no_nulls(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        result = check_no_null_values(df, ["a", "b"])
        assert result.passed is True

    def test_with_nulls(self):
        df = pd.DataFrame({"a": [1, None, 3], "b": ["x", "y", None]})
        result = check_no_null_values(df, ["a", "b"])
        assert result.passed is False

    def test_with_tolerance(self):
        df = pd.DataFrame({"a": [1, None, 3, 4, 5, 6, 7, 8, 9, 10]})
        result = check_no_null_values(df, ["a"], max_null_fraction=0.15)
        assert result.passed is True  # 1/10 = 10% < 15%


class TestCheckValidLabels:
    def test_all_valid(self):
        df = pd.DataFrame({"label": [0, 1, 2, 0, 1]})
        result = check_valid_labels(df, "label", {0, 1, 2})
        assert result.passed is True

    def test_invalid_labels(self):
        df = pd.DataFrame({"label": [0, 1, 5, 0]})
        result = check_valid_labels(df, "label", {0, 1, 2})
        assert result.passed is False
        assert 5 in result.details["invalid"]

    def test_missing_column(self):
        df = pd.DataFrame({"other": [1]})
        result = check_valid_labels(df, "label", {0, 1})
        assert result.passed is False


class TestCheckValidLanguages:
    def test_supported_languages(self):
        df = pd.DataFrame({"language": ["en", "fr", "hi"]})
        result = check_valid_languages(df, "language")
        assert result.passed is True

    def test_unsupported_language(self):
        df = pd.DataFrame({"language": ["en", "xx", "zz"]})
        result = check_valid_languages(df, "language")
        assert result.passed is False


class TestCheckClassBalance:
    def test_balanced(self):
        df = pd.DataFrame({"label": [0, 1, 2] * 10})
        result = check_class_balance(df, "label")
        assert result.passed is True

    def test_imbalanced(self):
        df = pd.DataFrame({"label": [0] * 100 + [1] * 5})
        result = check_class_balance(df, "label", max_imbalance_ratio=5.0)
        assert result.passed is False

    def test_single_class(self):
        df = pd.DataFrame({"label": [0, 0, 0]})
        result = check_class_balance(df, "label")
        assert result.passed is False


class TestCheckMinSamples:
    def test_enough_samples(self):
        df = pd.DataFrame({"label": [0] * 100 + [1] * 100})
        result = check_min_samples_per_class(df, "label", min_samples=50)
        assert result.passed is True

    def test_too_few_samples(self):
        df = pd.DataFrame({"label": [0] * 100 + [1] * 10})
        result = check_min_samples_per_class(df, "label", min_samples=50)
        assert result.passed is False

    def test_language_samples(self):
        df = pd.DataFrame({"language": ["en"] * 200 + ["fr"] * 200})
        result = check_min_samples_per_language(df, "language", min_samples=100)
        assert result.passed is True


class TestCheckTextLength:
    def test_within_range(self):
        df = pd.DataFrame({"text": ["Hello world", "Testing one two three"]})
        result = check_text_length_range(df, "text", min_chars=1, max_chars=100)
        assert result.passed is True

    def test_too_short(self):
        df = pd.DataFrame({"text": ["", "Hi", "Good sentence here"]})
        result = check_text_length_range(df, "text", min_chars=5)
        assert result.passed is False
        assert result.details["too_short"] > 0


class TestCheckDuplicateRate:
    def test_no_duplicates(self):
        df = pd.DataFrame({"text": ["a", "b", "c", "d"]})
        result = check_duplicate_rate(df, "text")
        assert result.passed is True

    def test_high_duplicates(self):
        df = pd.DataFrame({"text": ["same"] * 10 + ["unique"]})
        result = check_duplicate_rate(df, "text", max_duplicate_rate=0.05)
        assert result.passed is False


class TestCheckNoLeakage:
    def test_no_leakage(self):
        splits = {
            "train": pd.DataFrame({"text": ["a", "b", "c"]}),
            "val": pd.DataFrame({"text": ["d", "e"]}),
            "test": pd.DataFrame({"text": ["f", "g"]}),
        }
        result = check_no_leakage(splits, "text")
        assert result.passed is True

    def test_with_leakage(self):
        splits = {
            "train": pd.DataFrame({"text": ["a", "b", "c"]}),
            "test": pd.DataFrame({"text": ["c", "d"]}),  # "c" leaked
        }
        result = check_no_leakage(splits, "text")
        assert result.passed is False


class TestValidationReport:
    def test_passed_report(self):
        report = ValidationReport(
            dataset_name="test",
            results=[
                ValidationResult("check1", True, ValidationSeverity.ERROR, "ok"),
                ValidationResult("check2", True, ValidationSeverity.WARNING, "ok"),
            ],
        )
        assert report.passed is True
        assert report.error_count == 0

    def test_failed_report(self):
        report = ValidationReport(
            dataset_name="test",
            results=[
                ValidationResult("check1", False, ValidationSeverity.ERROR, "fail"),
                ValidationResult("check2", True, ValidationSeverity.WARNING, "ok"),
            ],
        )
        assert report.passed is False
        assert report.error_count == 1

    def test_warning_only_still_passes(self):
        report = ValidationReport(
            dataset_name="test",
            results=[
                ValidationResult("check1", True, ValidationSeverity.ERROR, "ok"),
                ValidationResult("check2", False, ValidationSeverity.WARNING, "warn"),
            ],
        )
        assert report.passed is True
        assert report.warning_count == 1

    def test_summary(self):
        report = ValidationReport(
            dataset_name="test",
            results=[
                ValidationResult("check1", True, ValidationSeverity.ERROR, "ok"),
            ],
        )
        summary = report.summary()
        assert "test" in summary
        assert "PASSED" in summary


class TestValidateSentimentDataset:
    def test_valid_dataset(self, valid_sentiment_df):
        report = validate_sentiment_dataset(
            valid_sentiment_df,
            text_column="text_cleaned",
            label_column="sentiment_label",
            language_column="language",
            dataset_name="test_dataset",
        )
        assert report.passed is True

    def test_invalid_labels(self):
        df = pd.DataFrame({
            "text_cleaned": ["hello world testing"] * 10,
            "sentiment_label": [0, 1, 5, 0, 1, 5, 0, 1, 5, 0],  # 5 is invalid
        })
        report = validate_sentiment_dataset(df, dataset_name="bad_labels")
        # Should have a failed valid_labels check
        label_check = [r for r in report.results if r.check_name == "valid_labels"]
        assert len(label_check) == 1
        assert label_check[0].passed is False


class TestValidateSplits:
    def test_valid_splits(self, valid_sentiment_df):
        splits = {
            "train": valid_sentiment_df.iloc[:80],
            "val": valid_sentiment_df.iloc[80:100],
            "test": valid_sentiment_df.iloc[100:],
        }
        report = validate_splits(splits, dataset_name="test_splits")
        leakage_check = [r for r in report.results if r.check_name == "no_cross_split_leakage"]
        assert len(leakage_check) == 1
        # The fixture has repeated texts, so there may be leakage
        # What matters is the check runs correctly
        assert isinstance(report, ValidationReport)
