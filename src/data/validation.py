"""Data validation using Great Expectations-style checks.

Provides schema validation, distribution checks, and data quality
assertions for processed datasets. Works both as standalone
validation and as part of the preprocessing pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

import pandas as pd
import numpy as np

from src.config.dataset_registry import Language, SentimentLabel, EkmanEmotion

logger = logging.getLogger(__name__)


# ── Validation Result Types ─────────────────────────────────────────────────


class ValidationSeverity(str, Enum):
    ERROR = "error"  # Must fix: blocks pipeline
    WARNING = "warning"  # Should fix: may affect quality
    INFO = "info"  # Informational only


@dataclass
class ValidationResult:
    """Result of a single validation check."""

    check_name: str
    passed: bool
    severity: ValidationSeverity
    message: str
    details: dict = field(default_factory=dict)


@dataclass
class ValidationReport:
    """Aggregated validation results for a dataset."""

    dataset_name: str
    results: list[ValidationResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True if no ERROR-level checks failed."""
        return all(
            r.passed for r in self.results
            if r.severity == ValidationSeverity.ERROR
        )

    @property
    def error_count(self) -> int:
        return sum(
            1 for r in self.results
            if not r.passed and r.severity == ValidationSeverity.ERROR
        )

    @property
    def warning_count(self) -> int:
        return sum(
            1 for r in self.results
            if not r.passed and r.severity == ValidationSeverity.WARNING
        )

    def summary(self) -> str:
        """Human-readable summary."""
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        lines = [
            f"Validation Report: {self.dataset_name}",
            f"  Total checks: {total}",
            f"  Passed: {passed}",
            f"  Errors: {self.error_count}",
            f"  Warnings: {self.warning_count}",
            f"  Status: {'PASSED' if self.passed else 'FAILED'}",
        ]
        if not self.passed:
            lines.append("  Failed checks:")
            for r in self.results:
                if not r.passed:
                    lines.append(f"    [{r.severity.value}] {r.check_name}: {r.message}")
        return "\n".join(lines)


# ── Schema Validation ───────────────────────────────────────────────────────


def check_required_columns(
    df: pd.DataFrame,
    required: list[str],
) -> ValidationResult:
    """Check that all required columns are present."""
    missing = [c for c in required if c not in df.columns]
    return ValidationResult(
        check_name="required_columns",
        passed=len(missing) == 0,
        severity=ValidationSeverity.ERROR,
        message=f"Missing columns: {missing}" if missing else "All required columns present",
        details={"missing": missing, "present": list(df.columns)},
    )


def check_no_null_values(
    df: pd.DataFrame,
    columns: list[str],
    max_null_fraction: float = 0.0,
) -> ValidationResult:
    """Check that specified columns have no (or few) null values."""
    null_counts = {}
    for col in columns:
        if col in df.columns:
            null_counts[col] = int(df[col].isna().sum())

    total = len(df)
    worst_fraction = max(
        (count / total for count in null_counts.values()),
        default=0.0,
    )

    passed = worst_fraction <= max_null_fraction
    return ValidationResult(
        check_name="no_null_values",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Null check passed (max fraction: {worst_fraction:.4f})"
            if passed
            else f"Null values found: {null_counts}"
        ),
        details={"null_counts": null_counts, "total_rows": total},
    )


def check_column_types(
    df: pd.DataFrame,
    expected_types: dict[str, str],
) -> ValidationResult:
    """Check column data types (basic: 'str', 'int', 'float')."""
    mismatches = {}
    for col, expected in expected_types.items():
        if col not in df.columns:
            continue
        actual = str(df[col].dtype)
        if expected == "str" and "object" not in actual and "string" not in actual:
            mismatches[col] = {"expected": expected, "actual": actual}
        elif expected == "int" and "int" not in actual:
            mismatches[col] = {"expected": expected, "actual": actual}
        elif expected == "float" and "float" not in actual:
            mismatches[col] = {"expected": expected, "actual": actual}

    return ValidationResult(
        check_name="column_types",
        passed=len(mismatches) == 0,
        severity=ValidationSeverity.WARNING,
        message=(
            "All column types match"
            if not mismatches
            else f"Type mismatches: {mismatches}"
        ),
        details={"mismatches": mismatches},
    )


# ── Value Range Checks ──────────────────────────────────────────────────────


def check_valid_labels(
    df: pd.DataFrame,
    label_column: str,
    valid_labels: set,
) -> ValidationResult:
    """Check that all labels are in the valid set."""
    if label_column not in df.columns:
        return ValidationResult(
            check_name="valid_labels",
            passed=False,
            severity=ValidationSeverity.ERROR,
            message=f"Label column '{label_column}' not found",
        )

    actual = set(df[label_column].dropna().unique())
    invalid = actual - valid_labels
    return ValidationResult(
        check_name="valid_labels",
        passed=len(invalid) == 0,
        severity=ValidationSeverity.ERROR,
        message=(
            f"All labels valid ({len(actual)} unique)"
            if not invalid
            else f"Invalid labels found: {invalid}"
        ),
        details={"valid": list(valid_labels), "invalid": list(invalid), "actual": list(actual)},
    )


def check_valid_languages(
    df: pd.DataFrame,
    language_column: str,
    valid_languages: set[str] | None = None,
) -> ValidationResult:
    """Check that all language codes are in the supported set."""
    if valid_languages is None:
        valid_languages = set(Language.all_codes())

    if language_column not in df.columns:
        return ValidationResult(
            check_name="valid_languages",
            passed=False,
            severity=ValidationSeverity.ERROR,
            message=f"Language column '{language_column}' not found",
        )

    actual = set(df[language_column].dropna().unique())
    invalid = actual - valid_languages
    return ValidationResult(
        check_name="valid_languages",
        passed=len(invalid) == 0,
        severity=ValidationSeverity.WARNING,
        message=(
            f"All language codes valid ({len(actual)} unique)"
            if not invalid
            else f"Unsupported languages found: {invalid}"
        ),
        details={"valid": list(valid_languages), "invalid": list(invalid)},
    )


# ── Distribution Checks ────────────────────────────────────────────────────


def check_class_balance(
    df: pd.DataFrame,
    label_column: str,
    max_imbalance_ratio: float = 10.0,
) -> ValidationResult:
    """Check that class imbalance is within acceptable bounds."""
    counts = df[label_column].value_counts()
    if len(counts) < 2:
        return ValidationResult(
            check_name="class_balance",
            passed=False,
            severity=ValidationSeverity.WARNING,
            message=f"Only {len(counts)} class(es) found",
            details={"counts": counts.to_dict()},
        )

    ratio = counts.max() / counts.min()
    return ValidationResult(
        check_name="class_balance",
        passed=bool(ratio <= max_imbalance_ratio),
        severity=ValidationSeverity.WARNING,
        message=(
            f"Class imbalance ratio: {ratio:.2f} (threshold: {max_imbalance_ratio})"
        ),
        details={
            "imbalance_ratio": float(ratio),
            "counts": counts.to_dict(),
            "threshold": max_imbalance_ratio,
        },
    )


def check_min_samples_per_class(
    df: pd.DataFrame,
    label_column: str,
    min_samples: int = 50,
) -> ValidationResult:
    """Check that each class has at least min_samples examples."""
    counts = df[label_column].value_counts()
    below = {str(k): int(v) for k, v in counts.items() if v < min_samples}

    return ValidationResult(
        check_name="min_samples_per_class",
        passed=len(below) == 0,
        severity=ValidationSeverity.WARNING,
        message=(
            f"All classes have >= {min_samples} samples"
            if not below
            else f"Classes below minimum: {below}"
        ),
        details={"min_samples": min_samples, "below_minimum": below},
    )


def check_min_samples_per_language(
    df: pd.DataFrame,
    language_column: str,
    min_samples: int = 100,
) -> ValidationResult:
    """Check that each language has sufficient samples."""
    counts = df[language_column].value_counts()
    below = {str(k): int(v) for k, v in counts.items() if v < min_samples}

    return ValidationResult(
        check_name="min_samples_per_language",
        passed=len(below) == 0,
        severity=ValidationSeverity.WARNING,
        message=(
            f"All languages have >= {min_samples} samples"
            if not below
            else f"Languages below minimum: {below}"
        ),
        details={"min_samples": min_samples, "below_minimum": below},
    )


# ── Text Quality Checks ────────────────────────────────────────────────────


def check_text_length_range(
    df: pd.DataFrame,
    text_column: str,
    min_chars: int = 1,
    max_chars: int = 5000,
) -> ValidationResult:
    """Check that text lengths fall within expected range."""
    lengths = df[text_column].astype(str).str.len()
    too_short = int((lengths < min_chars).sum())
    too_long = int((lengths > max_chars).sum())

    passed = too_short == 0 and too_long == 0
    return ValidationResult(
        check_name="text_length_range",
        passed=passed,
        severity=ValidationSeverity.WARNING,
        message=(
            f"All texts within [{min_chars}, {max_chars}] chars"
            if passed
            else f"Out of range: {too_short} too short, {too_long} too long"
        ),
        details={
            "too_short": too_short,
            "too_long": too_long,
            "min_length": int(lengths.min()),
            "max_length": int(lengths.max()),
            "mean_length": float(lengths.mean()),
        },
    )


def check_duplicate_rate(
    df: pd.DataFrame,
    text_column: str,
    max_duplicate_rate: float = 0.05,
) -> ValidationResult:
    """Check that duplicate rate is below threshold."""
    total = len(df)
    unique = df[text_column].nunique()
    duplicates = total - unique
    rate = duplicates / max(total, 1)

    return ValidationResult(
        check_name="duplicate_rate",
        passed=rate <= max_duplicate_rate,
        severity=ValidationSeverity.WARNING,
        message=(
            f"Duplicate rate: {rate:.4f} (threshold: {max_duplicate_rate})"
        ),
        details={
            "total": total,
            "unique": unique,
            "duplicates": duplicates,
            "rate": float(rate),
        },
    )


# ── Cross-Split Leakage Check ──────────────────────────────────────────────


def check_no_leakage(
    splits: dict[str, pd.DataFrame],
    text_column: str,
) -> ValidationResult:
    """Check that no texts appear in multiple splits (train/val/test).

    Args:
        splits: Dict mapping split name to DataFrame.
        text_column: Column with text to check.

    Returns:
        ValidationResult indicating whether leakage was detected.
    """
    split_names = list(splits.keys())
    leaks = {}

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            name_i = split_names[i]
            name_j = split_names[j]
            texts_i = set(splits[name_i][text_column].dropna())
            texts_j = set(splits[name_j][text_column].dropna())
            overlap = texts_i & texts_j
            if overlap:
                key = f"{name_i}<->{name_j}"
                leaks[key] = len(overlap)

    return ValidationResult(
        check_name="no_cross_split_leakage",
        passed=len(leaks) == 0,
        severity=ValidationSeverity.ERROR,
        message=(
            "No cross-split text leakage detected"
            if not leaks
            else f"Leakage detected: {leaks}"
        ),
        details={"leaks": leaks},
    )


# ── Validation Suites ──────────────────────────────────────────────────────


def validate_sentiment_dataset(
    df: pd.DataFrame,
    text_column: str = "text_cleaned",
    label_column: str = "sentiment_label",
    language_column: str = "language",
    dataset_name: str = "unknown",
) -> ValidationReport:
    """Run full validation suite for a sentiment dataset.

    Runs schema, value range, distribution, and quality checks.

    Args:
        df: Processed DataFrame.
        text_column: Column with cleaned text.
        label_column: Column with sentiment labels.
        language_column: Column with language codes.
        dataset_name: Name for the report.

    Returns:
        ValidationReport with all check results.
    """
    report = ValidationReport(dataset_name=dataset_name)

    valid_sentiments = {label.value for label in SentimentLabel}

    # Schema checks
    report.results.append(
        check_required_columns(df, [text_column, label_column])
    )
    report.results.append(
        check_no_null_values(df, [text_column, label_column])
    )

    # Label checks
    report.results.append(
        check_valid_labels(df, label_column, valid_sentiments)
    )

    # Language checks (optional column)
    if language_column in df.columns:
        report.results.append(
            check_valid_languages(df, language_column)
        )
        report.results.append(
            check_min_samples_per_language(df, language_column)
        )

    # Distribution checks
    report.results.append(
        check_class_balance(df, label_column)
    )
    report.results.append(
        check_min_samples_per_class(df, label_column)
    )

    # Quality checks
    report.results.append(
        check_text_length_range(df, text_column, min_chars=3, max_chars=5000)
    )
    report.results.append(
        check_duplicate_rate(df, text_column)
    )

    logger.info(report.summary())
    return report


def validate_splits(
    splits: dict[str, pd.DataFrame],
    text_column: str = "text_cleaned",
    label_column: str = "sentiment_label",
    dataset_name: str = "unknown",
) -> ValidationReport:
    """Validate train/val/test splits for consistency and leakage.

    Args:
        splits: Dict mapping split name to DataFrame.
        text_column: Column with text.
        label_column: Column with labels.
        dataset_name: Name for the report.

    Returns:
        ValidationReport with split-level checks.
    """
    report = ValidationReport(dataset_name=f"{dataset_name}_splits")

    # Cross-split leakage
    report.results.append(
        check_no_leakage(splits, text_column)
    )

    # Check each split has minimum samples
    for split_name, split_df in splits.items():
        min_samples = 50 if split_name in ("val", "test") else 100
        counts = split_df[label_column].value_counts()
        below = {str(k): int(v) for k, v in counts.items() if v < min_samples}

        report.results.append(
            ValidationResult(
                check_name=f"{split_name}_min_samples",
                passed=len(below) == 0,
                severity=ValidationSeverity.WARNING,
                message=(
                    f"{split_name}: All classes >= {min_samples}"
                    if not below
                    else f"{split_name}: Classes below minimum: {below}"
                ),
                details={"split": split_name, "below_minimum": below},
            )
        )

    # Check label distributions are similar across splits
    split_dists = {}
    for split_name, split_df in splits.items():
        dist = split_df[label_column].value_counts(normalize=True).sort_index()
        split_dists[split_name] = dist

    if "train" in split_dists and "test" in split_dists:
        train_dist = split_dists["train"]
        test_dist = split_dists["test"]
        # Align indices
        all_labels = sorted(set(train_dist.index) | set(test_dist.index))
        train_aligned = np.array([train_dist.get(l, 0) for l in all_labels])
        test_aligned = np.array([test_dist.get(l, 0) for l in all_labels])
        max_diff = float(np.max(np.abs(train_aligned - test_aligned)))

        report.results.append(
            ValidationResult(
                check_name="split_distribution_similarity",
                passed=max_diff < 0.10,
                severity=ValidationSeverity.WARNING,
                message=(
                    f"Max label distribution diff between train/test: {max_diff:.4f}"
                ),
                details={
                    "max_diff": max_diff,
                    "train_dist": {str(k): float(v) for k, v in train_dist.items()},
                    "test_dist": {str(k): float(v) for k, v in test_dist.items()},
                },
            )
        )

    logger.info(report.summary())
    return report
