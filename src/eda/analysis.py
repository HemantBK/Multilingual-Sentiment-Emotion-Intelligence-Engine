"""EDA analysis functions for multilingual sentiment datasets.

Provides reusable functions for profiling datasets: label distributions,
text statistics, language purity checks, duplicate detection, class
imbalance metrics, and dataset quality scoring.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd
import numpy as np


# ── Text Statistics ──────────────────────────────────────────────────────────


@dataclass
class TextStats:
    """Aggregated text statistics for a dataset or subset."""

    count: int = 0
    char_length: dict[str, float] = field(default_factory=dict)  # mean, std, min, max, median
    word_count: dict[str, float] = field(default_factory=dict)
    avg_words_per_sample: float = 0.0
    empty_count: int = 0
    emoji_count_total: int = 0
    url_count_total: int = 0
    mention_count_total: int = 0


_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001F900-\U0001F9FF"  # supplemental symbols
    "\U0001FA00-\U0001FA6F"  # chess symbols
    "\U0001FA70-\U0001FAFF"  # symbols extended-A
    "]+",
    flags=re.UNICODE,
)

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_MENTION_PATTERN = re.compile(r"@\w+")


def compute_text_stats(texts: pd.Series) -> TextStats:
    """Compute text statistics for a Series of strings.

    Args:
        texts: Pandas Series of text strings.

    Returns:
        TextStats with character length, word count, and special token counts.
    """
    texts = texts.dropna().astype(str)

    char_lengths = texts.str.len()
    word_counts = texts.str.split().str.len()
    empties = (texts.str.strip() == "").sum()

    emoji_counts = texts.apply(lambda t: len(_EMOJI_PATTERN.findall(t)))
    url_counts = texts.apply(lambda t: len(_URL_PATTERN.findall(t)))
    mention_counts = texts.apply(lambda t: len(_MENTION_PATTERN.findall(t)))

    def _describe(series: pd.Series) -> dict[str, float]:
        return {
            "mean": float(series.mean()),
            "std": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "q25": float(series.quantile(0.25)),
            "q75": float(series.quantile(0.75)),
        }

    return TextStats(
        count=len(texts),
        char_length=_describe(char_lengths),
        word_count=_describe(word_counts),
        avg_words_per_sample=float(word_counts.mean()),
        empty_count=int(empties),
        emoji_count_total=int(emoji_counts.sum()),
        url_count_total=int(url_counts.sum()),
        mention_count_total=int(mention_counts.sum()),
    )


# ── Label Distribution ───────────────────────────────────────────────────────


def label_distribution(
    df: pd.DataFrame,
    label_column: str,
    group_by: str | None = None,
) -> pd.DataFrame:
    """Compute label distribution, optionally grouped by another column.

    Args:
        df: Input DataFrame.
        label_column: Column containing labels.
        group_by: Optional column to group by (e.g., "language").

    Returns:
        DataFrame with columns: [group_by], label, count, percentage.
    """
    if group_by:
        grouped = (
            df.groupby([group_by, label_column])
            .size()
            .reset_index(name="count")
        )
        totals = grouped.groupby(group_by)["count"].transform("sum")
        grouped["percentage"] = (grouped["count"] / totals * 100).round(2)
        return grouped.sort_values([group_by, label_column])
    else:
        counts = df[label_column].value_counts().reset_index()
        counts.columns = [label_column, "count"]
        counts["percentage"] = (counts["count"] / counts["count"].sum() * 100).round(2)
        return counts.sort_values(label_column)


# ── Class Imbalance ──────────────────────────────────────────────────────────


def class_imbalance_ratio(df: pd.DataFrame, label_column: str) -> dict[str, float]:
    """Compute class imbalance metrics.

    Returns:
        Dict with imbalance_ratio (max/min class size), and per-class fractions.
    """
    counts = df[label_column].value_counts()
    total = counts.sum()

    return {
        "imbalance_ratio": float(counts.max() / counts.min()) if counts.min() > 0 else float("inf"),
        "majority_class": str(counts.index[0]),
        "majority_fraction": float(counts.iloc[0] / total),
        "minority_class": str(counts.index[-1]),
        "minority_fraction": float(counts.iloc[-1] / total),
        "class_fractions": {str(k): float(v / total) for k, v in counts.items()},
    }


def imbalance_per_language(
    df: pd.DataFrame,
    label_column: str,
    language_column: str = "language",
) -> pd.DataFrame:
    """Compute imbalance ratio per language.

    Returns:
        DataFrame with columns: language, imbalance_ratio, majority_class, minority_class.
    """
    rows = []
    for lang in df[language_column].unique():
        subset = df[df[language_column] == lang]
        metrics = class_imbalance_ratio(subset, label_column)
        rows.append({
            "language": lang,
            "sample_count": len(subset),
            "imbalance_ratio": metrics["imbalance_ratio"],
            "majority_class": metrics["majority_class"],
            "minority_class": metrics["minority_class"],
            "majority_fraction": metrics["majority_fraction"],
        })
    return pd.DataFrame(rows).sort_values("language")


# ── Duplicate Detection ──────────────────────────────────────────────────────


def find_exact_duplicates(texts: pd.Series) -> dict[str, int | float]:
    """Count exact duplicate texts.

    Returns:
        Dict with total, unique, duplicate count and percentage.
    """
    total = len(texts)
    unique = texts.nunique()
    dupes = total - unique

    return {
        "total": total,
        "unique": unique,
        "duplicates": dupes,
        "duplicate_percentage": round(dupes / total * 100, 2) if total > 0 else 0.0,
    }


def find_near_duplicates_sample(
    texts: pd.Series,
    sample_size: int = 10_000,
    threshold: float = 0.85,
    num_perm: int = 128,
    seed: int = 42,
) -> dict[str, int | float]:
    """Estimate near-duplicate count using MinHash on a sample.

    Uses character n-gram (n=3) shingling with MinHash signatures.

    Args:
        texts: Series of text strings.
        sample_size: Number of texts to sample for near-duplicate estimation.
        threshold: Jaccard similarity threshold for near-duplicates.
        num_perm: Number of MinHash permutations.
        seed: Random seed for sampling.

    Returns:
        Dict with estimated near-duplicate count and percentage.
    """
    texts = texts.dropna().astype(str)

    if len(texts) > sample_size:
        texts = texts.sample(n=sample_size, random_state=seed)

    # Simple approach: character 3-gram shingling + hash comparison
    def _shingle_hash(text: str, n: int = 3) -> set[int]:
        text = text.lower().strip()
        if len(text) < n:
            return {hash(text)}
        return {hash(text[i : i + n]) for i in range(len(text) - n + 1)}

    shingle_sets = [_shingle_hash(t) for t in texts]

    # Pairwise Jaccard on a smaller subsample to estimate rate
    check_size = min(2000, len(shingle_sets))
    near_dupe_count = 0

    rng = np.random.RandomState(seed)
    indices = rng.choice(len(shingle_sets), size=check_size, replace=False)

    for i in range(len(indices)):
        for j in range(i + 1, min(i + 50, len(indices))):  # Check nearby pairs
            s1 = shingle_sets[indices[i]]
            s2 = shingle_sets[indices[j]]
            if not s1 or not s2:
                continue
            jaccard = len(s1 & s2) / len(s1 | s2)
            if jaccard >= threshold:
                near_dupe_count += 1

    # Extrapolate to full dataset
    pairs_checked = sum(min(50, len(indices) - i - 1) for i in range(len(indices)))
    dupe_rate = near_dupe_count / max(pairs_checked, 1)

    return {
        "sample_size": len(texts),
        "pairs_checked": pairs_checked,
        "near_duplicates_found": near_dupe_count,
        "estimated_dupe_rate": round(dupe_rate * 100, 4),
        "threshold": threshold,
    }


# ── Language Purity ──────────────────────────────────────────────────────────


def check_language_purity(
    df: pd.DataFrame,
    text_column: str,
    expected_language_column: str,
    sample_size: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Check language purity by running language detection on a sample.

    Requires the fastText model to be downloaded.

    Args:
        df: DataFrame with text and expected language columns.
        text_column: Column containing text.
        expected_language_column: Column containing expected language code.
        sample_size: Number of samples to check.
        seed: Random seed.

    Returns:
        DataFrame with columns: expected, detected, confidence, is_mismatch.
    """
    from src.data.language_detector import LanguageDetector

    detector = LanguageDetector()

    sample = df.sample(n=min(sample_size, len(df)), random_state=seed)
    results = []

    for _, row in sample.iterrows():
        text = str(row[text_column])
        expected = str(row[expected_language_column])
        detection = detector.detect(text)

        results.append({
            "expected": expected,
            "detected": detection.language,
            "confidence": detection.confidence,
            "is_code_switched": detection.is_code_switched,
            "is_mismatch": expected != detection.language,
        })

    return pd.DataFrame(results)


def language_purity_summary(purity_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize language purity check results.

    Args:
        purity_df: Output from check_language_purity.

    Returns:
        DataFrame with mismatch rate per expected language.
    """
    summary = (
        purity_df.groupby("expected")
        .agg(
            total=("is_mismatch", "count"),
            mismatches=("is_mismatch", "sum"),
            avg_confidence=("confidence", "mean"),
        )
        .reset_index()
    )
    summary["mismatch_rate"] = (summary["mismatches"] / summary["total"] * 100).round(2)
    return summary.sort_values("expected")


# ── Emoji & Special Character Analysis ───────────────────────────────────────


def emoji_frequency(texts: pd.Series, top_n: int = 20) -> list[tuple[str, int]]:
    """Count emoji frequency across all texts.

    Returns:
        List of (emoji, count) tuples sorted by count descending.
    """
    all_emojis: list[str] = []
    for text in texts.dropna().astype(str):
        all_emojis.extend(_EMOJI_PATTERN.findall(text))

    return Counter(all_emojis).most_common(top_n)


def special_char_analysis(texts: pd.Series) -> dict[str, int]:
    """Count special character categories across texts.

    Returns:
        Dict mapping character category to total count.
    """
    categories: Counter = Counter()

    for text in texts.dropna().astype(str):
        for char in text:
            cat = unicodedata.category(char)
            categories[cat] += 1

    # Group into readable categories
    grouped = {
        "letters": sum(v for k, v in categories.items() if k.startswith("L")),
        "numbers": sum(v for k, v in categories.items() if k.startswith("N")),
        "punctuation": sum(v for k, v in categories.items() if k.startswith("P")),
        "symbols": sum(v for k, v in categories.items() if k.startswith("S")),
        "separators": sum(v for k, v in categories.items() if k.startswith("Z")),
        "control": sum(v for k, v in categories.items() if k.startswith("C")),
        "marks": sum(v for k, v in categories.items() if k.startswith("M")),
    }
    return grouped


# ── Cross-Dataset Label Alignment ────────────────────────────────────────────


def compare_label_distributions(
    datasets: dict[str, pd.DataFrame],
    label_column: str,
) -> pd.DataFrame:
    """Compare label distributions across multiple datasets.

    Args:
        datasets: Dict mapping dataset name to DataFrame.
        label_column: Column containing labels.

    Returns:
        DataFrame with one row per dataset, columns per label showing percentages.
    """
    rows = []
    for name, df in datasets.items():
        counts = df[label_column].value_counts(normalize=True)
        row = {"dataset": name, "total_samples": len(df)}
        for label, frac in counts.items():
            row[f"pct_{label}"] = round(frac * 100, 2)
        rows.append(row)

    return pd.DataFrame(rows).sort_values("dataset")


# ── Dataset Quality Scorecard ────────────────────────────────────────────────


@dataclass
class DatasetQualityScore:
    """Quality assessment for a single dataset."""

    name: str
    total_samples: int
    completeness: float  # Fraction of non-null text fields (0-1)
    label_consistency: float  # 1.0 if all labels are valid, lower if issues
    text_quality: float  # Based on avg text length, low=very short texts
    language_purity: float  # Fraction of correctly-languaged samples (0-1)
    duplicate_rate: float  # Fraction of exact duplicates (0-1)
    overall_score: float = 0.0  # Weighted average

    def __post_init__(self):
        self.overall_score = round(
            0.25 * self.completeness
            + 0.25 * self.label_consistency
            + 0.20 * self.text_quality
            + 0.20 * self.language_purity
            + 0.10 * (1.0 - min(self.duplicate_rate, 1.0)),
            3,
        )


def compute_quality_score(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    valid_labels: set | None = None,
    min_text_length: int = 10,
) -> DatasetQualityScore:
    """Compute a quality score for a dataset.

    Args:
        df: Input DataFrame.
        text_column: Column with text.
        label_column: Column with labels.
        valid_labels: Set of expected valid labels. If None, all labels considered valid.
        min_text_length: Minimum character length for "quality" text.

    Returns:
        DatasetQualityScore with per-dimension and overall score.
    """
    total = len(df)
    if total == 0:
        return DatasetQualityScore(
            name="empty", total_samples=0,
            completeness=0, label_consistency=0,
            text_quality=0, language_purity=1.0, duplicate_rate=0,
        )

    # Completeness: non-null text
    non_null = df[text_column].notna().sum()
    completeness = non_null / total

    # Label consistency
    if valid_labels:
        valid_count = df[label_column].isin(valid_labels).sum()
        label_consistency = valid_count / total
    else:
        label_consistency = 1.0 - (df[label_column].isna().sum() / total)

    # Text quality: fraction of texts above minimum length
    texts = df[text_column].dropna().astype(str)
    quality_texts = (texts.str.len() >= min_text_length).sum()
    text_quality = quality_texts / max(len(texts), 1)

    # Duplicate rate
    dupe_info = find_exact_duplicates(texts)
    duplicate_rate = dupe_info["duplicate_percentage"] / 100

    return DatasetQualityScore(
        name="",  # Set by caller
        total_samples=total,
        completeness=round(completeness, 3),
        label_consistency=round(label_consistency, 3),
        text_quality=round(text_quality, 3),
        language_purity=1.0,  # Requires fastText, set separately
        duplicate_rate=round(duplicate_rate, 3),
    )
