"""Stratified train/val/test splitting with leakage prevention.

Splits datasets while maintaining label and language distribution
proportions across splits. Verifies no cross-split text leakage.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from src.config.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)


@dataclass
class SplitConfig:
    """Configuration for dataset splitting."""

    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    seed: int = 42
    stratify_columns: list[str] | None = None
    verify_no_leakage: bool = True

    def __post_init__(self):
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 0.001:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.3f} "
                f"({self.train_ratio} + {self.val_ratio} + {self.test_ratio})"
            )


@dataclass
class SplitResult:
    """Result of a dataset split operation."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    stats: dict

    def as_dict(self) -> dict[str, pd.DataFrame]:
        return {"train": self.train, "val": self.val, "test": self.test}


def create_stratify_key(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.Series:
    """Create a composite stratification key from multiple columns.

    Combines multiple columns into a single string key for
    stratified splitting. Handles rare combinations by grouping
    them into an "other" category when a combination has fewer
    than 2 samples (minimum needed for stratification).

    Args:
        df: DataFrame with the columns to stratify on.
        columns: List of column names to combine.

    Returns:
        Series of stratification keys.
    """
    present = [c for c in columns if c in df.columns]
    if not present:
        return pd.Series(["all"] * len(df), index=df.index)

    key = df[present[0]].astype(str)
    for col in present[1:]:
        key = key + "_" + df[col].astype(str)

    # Group rare combinations
    counts = key.value_counts()
    rare = set(counts[counts < 2].index)
    if rare:
        key = key.apply(lambda k: "rare_combo" if k in rare else k)

    return key


def stratified_split(
    df: pd.DataFrame,
    config: SplitConfig | None = None,
) -> SplitResult:
    """Split DataFrame into train/val/test with stratification.

    Uses two-step splitting:
    1. Split off test set
    2. Split remaining into train and val

    Maintains approximate label/language proportions in each split.

    Args:
        df: Input DataFrame to split.
        config: Split configuration. Uses defaults if None.

    Returns:
        SplitResult with train, val, test DataFrames and statistics.
    """
    if config is None:
        config = SplitConfig()

    if len(df) < 10:
        logger.warning(f"Very small dataset ({len(df)} rows), splitting may not be meaningful")

    stratify_key = None
    if config.stratify_columns:
        stratify_key = create_stratify_key(df, config.stratify_columns)
        # Check if stratification is feasible
        min_count = stratify_key.value_counts().min()
        if min_count < 2:
            logger.warning(
                "Some stratification groups have < 2 samples. "
                "Falling back to non-stratified split."
            )
            stratify_key = None

    # Step 1: Split off test set
    test_size = config.test_ratio
    val_relative = config.val_ratio / (config.train_ratio + config.val_ratio)

    train_val, test = train_test_split(
        df,
        test_size=test_size,
        random_state=config.seed,
        stratify=stratify_key,
    )

    # Step 2: Split train_val into train and val
    stratify_key_tv = None
    if config.stratify_columns:
        stratify_key_tv = create_stratify_key(train_val, config.stratify_columns)
        min_count = stratify_key_tv.value_counts().min()
        if min_count < 2:
            stratify_key_tv = None

    train, val = train_test_split(
        train_val,
        test_size=val_relative,
        random_state=config.seed,
        stratify=stratify_key_tv,
    )

    # Reset indices
    train = train.reset_index(drop=True)
    val = val.reset_index(drop=True)
    test = test.reset_index(drop=True)

    # Compute stats
    stats = {
        "total": len(df),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "train_pct": round(len(train) / len(df) * 100, 1),
        "val_pct": round(len(val) / len(df) * 100, 1),
        "test_pct": round(len(test) / len(df) * 100, 1),
    }

    # Verify no leakage
    if config.verify_no_leakage:
        leakage = _check_leakage(train, val, test)
        stats["leakage"] = leakage
        if any(v > 0 for v in leakage.values()):
            logger.error(f"Cross-split leakage detected: {leakage}")

    logger.info(
        f"Split: {stats['train']} train ({stats['train_pct']}%), "
        f"{stats['val']} val ({stats['val_pct']}%), "
        f"{stats['test']} test ({stats['test_pct']}%)"
    )

    return SplitResult(train=train, val=val, test=test, stats=stats)


def _check_leakage(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    text_column: str = "text_cleaned",
) -> dict[str, int]:
    """Check for text overlap between splits."""
    leakage = {}

    if text_column not in train.columns:
        return leakage

    train_texts = set(train[text_column].dropna())
    val_texts = set(val[text_column].dropna())
    test_texts = set(test[text_column].dropna())

    leakage["train_val"] = len(train_texts & val_texts)
    leakage["train_test"] = len(train_texts & test_texts)
    leakage["val_test"] = len(val_texts & test_texts)

    return leakage


# ── Save & Load Splits ─────────────────────────────────────────────────────


def save_splits(
    result: SplitResult,
    output_dir: str | Path | None = None,
    compression: str = "snappy",
) -> dict[str, Path]:
    """Save splits to Parquet files and stats to JSON.

    Args:
        result: SplitResult from stratified_split.
        output_dir: Directory to save files. Defaults to data/processed/.
        compression: Parquet compression (snappy, gzip, etc.).

    Returns:
        Dict mapping split names to saved file paths.
    """
    if output_dir is None:
        output_dir = PROJECT_ROOT / "data" / "processed"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    for split_name, split_df in result.as_dict().items():
        path = output_dir / f"{split_name}.parquet"
        split_df.to_parquet(str(path), compression=compression, index=False)
        paths[split_name] = path
        logger.info(f"Saved {split_name}: {len(split_df)} rows -> {path}")

    # Save stats
    stats_path = output_dir / "split_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(result.stats, f, indent=2, default=str)
    paths["stats"] = stats_path

    return paths


def load_splits(
    input_dir: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load train/val/test splits from Parquet files.

    Args:
        input_dir: Directory containing split files. Defaults to data/processed/.

    Returns:
        Dict mapping split names to DataFrames.
    """
    if input_dir is None:
        input_dir = PROJECT_ROOT / "data" / "processed"

    input_dir = Path(input_dir)
    splits = {}

    for split_name in ("train", "val", "test"):
        path = input_dir / f"{split_name}.parquet"
        if path.exists():
            splits[split_name] = pd.read_parquet(str(path))
            logger.info(f"Loaded {split_name}: {len(splits[split_name])} rows")
        else:
            logger.warning(f"Split file not found: {path}")

    return splits
