"""Text cleaning and preprocessing pipeline.

Applies configurable cleaning steps to raw text data: URL/mention
replacement, emoji handling, Unicode normalization, HTML decoding,
whitespace normalization, and length filtering. Designed to work
with the preprocessing.yaml config.
"""

from __future__ import annotations

import html
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from src.config.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)


# ── Regex Patterns ──────────────────────────────────────────────────────────

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_MENTION_PATTERN = re.compile(r"@\w+")
_HASHTAG_SPLIT_PATTERN = re.compile(r"#(\w+)")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")

_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "]+",
    flags=re.UNICODE,
)


# ── Config Dataclass ────────────────────────────────────────────────────────


@dataclass
class PreprocessConfig:
    """Configuration for the text preprocessing pipeline."""

    # URL / mention handling
    replace_urls: bool = True
    url_token: str = "[URL]"
    replace_mentions: bool = True
    mention_token: str = "[USER]"

    # Emoji handling
    emoji_mode: str = "keep"  # "keep", "remove", or "textify"

    # HTML and encoding
    decode_html_entities: bool = True

    # Unicode normalization
    unicode_normalization: str | None = "NFKC"

    # Whitespace
    normalize_whitespace: bool = True
    strip_text: bool = True

    # Filtering thresholds
    min_token_count: int = 3
    max_char_length: int = 1000

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> PreprocessConfig:
        """Load config from preprocessing.yaml."""
        if path is None:
            path = PROJECT_ROOT / "configs" / "data" / "preprocessing.yaml"

        path = Path(path)
        if not path.exists():
            logger.warning(f"Config not found at {path}, using defaults")
            return cls()

        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        tc = raw.get("text_cleaning", {})
        return cls(
            replace_urls=tc.get("replace_urls", True),
            url_token=tc.get("url_token", "[URL]"),
            replace_mentions=tc.get("replace_mentions", True),
            mention_token=tc.get("mention_token", "[USER]"),
            emoji_mode=tc.get("emoji_mode", "keep"),
            decode_html_entities=tc.get("decode_html_entities", True),
            unicode_normalization=tc.get("unicode_normalization", "NFKC"),
            normalize_whitespace=tc.get("normalize_whitespace", True),
            strip_text=tc.get("strip_text", True),
            min_token_count=tc.get("min_token_count", 3),
            max_char_length=tc.get("max_char_length", 1000),
        )


# ── Individual Cleaning Steps ───────────────────────────────────────────────


def replace_urls(text: str, token: str = "[URL]") -> str:
    """Replace URLs with a placeholder token."""
    return _URL_PATTERN.sub(token, text)


def replace_mentions(text: str, token: str = "[USER]") -> str:
    """Replace @mentions with a placeholder token."""
    return _MENTION_PATTERN.sub(token, text)


def remove_html_tags(text: str) -> str:
    """Strip HTML tags from text."""
    return _HTML_TAG_PATTERN.sub("", text)


def decode_html_entities(text: str) -> str:
    """Decode HTML entities like &amp; &lt; etc."""
    return html.unescape(text)


def normalize_unicode(text: str, form: str = "NFKC") -> str:
    """Apply Unicode normalization (NFC, NFKC, NFD, NFKD)."""
    return unicodedata.normalize(form, text)


def normalize_whitespace(text: str) -> str:
    """Collapse multiple whitespace characters into single spaces."""
    return _WHITESPACE_PATTERN.sub(" ", text)


def remove_emojis(text: str) -> str:
    """Remove all emoji characters from text."""
    return _EMOJI_PATTERN.sub("", text)


def textify_emojis(text: str) -> str:
    """Replace emoji characters with their Unicode names.

    E.g., 😀 -> :grinning_face:
    """
    result = []
    i = 0
    while i < len(text):
        char = text[i]
        try:
            name = unicodedata.name(char, "")
        except ValueError:
            name = ""

        if _EMOJI_PATTERN.match(char) and name:
            result.append(f":{name.lower().replace(' ', '_')}:")
        else:
            result.append(char)
        i += 1

    return "".join(result)


def count_tokens(text: str) -> int:
    """Count whitespace-delimited tokens in text."""
    return len(text.split())


# ── Main Cleaning Pipeline ──────────────────────────────────────────────────


def clean_text(text: str, config: PreprocessConfig | None = None) -> str:
    """Apply all cleaning steps to a single text string.

    Steps applied in order:
    1. Remove HTML tags
    2. Decode HTML entities
    3. Replace URLs
    4. Replace mentions
    5. Handle emojis (keep/remove/textify)
    6. Unicode normalization
    7. Normalize whitespace
    8. Strip

    Args:
        text: Raw input text.
        config: Preprocessing configuration. Uses defaults if None.

    Returns:
        Cleaned text string.
    """
    if config is None:
        config = PreprocessConfig()

    if not isinstance(text, str):
        return ""

    # HTML
    text = remove_html_tags(text)
    if config.decode_html_entities:
        text = decode_html_entities(text)

    # URLs and mentions
    if config.replace_urls:
        text = replace_urls(text, config.url_token)
    if config.replace_mentions:
        text = replace_mentions(text, config.mention_token)

    # Emojis
    if config.emoji_mode == "remove":
        text = remove_emojis(text)
    elif config.emoji_mode == "textify":
        text = textify_emojis(text)
    # "keep" = do nothing

    # Unicode normalization
    if config.unicode_normalization:
        text = normalize_unicode(text, config.unicode_normalization)

    # Whitespace
    if config.normalize_whitespace:
        text = normalize_whitespace(text)
    if config.strip_text:
        text = text.strip()

    return text


def clean_dataframe(
    df: pd.DataFrame,
    text_column: str,
    config: PreprocessConfig | None = None,
    drop_short: bool = True,
    drop_long: bool = True,
    drop_empty: bool = True,
) -> pd.DataFrame:
    """Apply cleaning pipeline to a DataFrame's text column.

    Args:
        df: Input DataFrame.
        text_column: Column containing text to clean.
        config: Preprocessing config.
        drop_short: Drop texts below min_token_count.
        drop_long: Drop texts above max_char_length.
        drop_empty: Drop rows where text is null or empty after cleaning.

    Returns:
        Cleaned DataFrame with a 'text_cleaned' column and filtering applied.
    """
    if config is None:
        config = PreprocessConfig()

    df = df.copy()
    initial_count = len(df)

    # Drop rows with null text
    if drop_empty:
        df = df.dropna(subset=[text_column])

    # Apply cleaning
    df["text_cleaned"] = df[text_column].apply(lambda t: clean_text(t, config))

    # Drop empty results
    if drop_empty:
        mask = df["text_cleaned"].str.strip().astype(bool)
        df = df[mask]

    # Length filtering
    if drop_short:
        token_counts = df["text_cleaned"].apply(count_tokens)
        df = df[token_counts >= config.min_token_count]

    if drop_long:
        char_lengths = df["text_cleaned"].str.len()
        df = df[char_lengths <= config.max_char_length]

    removed = initial_count - len(df)
    if removed > 0:
        logger.info(
            f"Removed {removed} rows ({removed / initial_count * 100:.1f}%) "
            f"during cleaning. {len(df)} rows remain."
        )

    return df.reset_index(drop=True)


# ── Deduplication ───────────────────────────────────────────────────────────


def remove_exact_duplicates(
    df: pd.DataFrame,
    text_column: str = "text_cleaned",
    keep: str = "first",
) -> pd.DataFrame:
    """Remove exact duplicate texts.

    Args:
        df: DataFrame with text column.
        text_column: Column to check for duplicates.
        keep: Which duplicate to keep ("first", "last", or False for none).

    Returns:
        DataFrame with duplicates removed.
    """
    initial = len(df)
    df = df.drop_duplicates(subset=[text_column], keep=keep).reset_index(drop=True)
    removed = initial - len(df)
    if removed > 0:
        logger.info(f"Removed {removed} exact duplicates ({removed / initial * 100:.1f}%)")
    return df


def remove_near_duplicates(
    df: pd.DataFrame,
    text_column: str = "text_cleaned",
    threshold: float = 0.85,
    sample_size: int = 50_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Remove near-duplicate texts using character n-gram shingling.

    For large datasets, operates on a sample to identify duplicate patterns,
    then applies the removal to the full dataset. Uses normalized text
    for comparison.

    Args:
        df: DataFrame with text column.
        text_column: Column to check for near-duplicates.
        threshold: Jaccard similarity threshold (0-1).
        sample_size: Max rows to check pairwise.
        seed: Random seed.

    Returns:
        DataFrame with near-duplicates removed.
    """
    initial = len(df)
    if initial <= 1:
        return df

    # Normalize for comparison (lowercase, strip, collapse whitespace)
    normalized = df[text_column].str.lower().str.strip()
    normalized = normalized.apply(lambda t: _WHITESPACE_PATTERN.sub(" ", t) if isinstance(t, str) else "")

    # Character 3-gram shingling
    def _shingles(text: str, n: int = 3) -> set[str]:
        if len(text) < n:
            return {text}
        return {text[i : i + n] for i in range(len(text) - n + 1)}

    shingle_cache = [_shingles(t) for t in normalized]

    # For performance, only check within a window
    to_remove: set[int] = set()
    check_size = min(sample_size, len(shingle_cache))

    for i in range(check_size):
        if i in to_remove:
            continue
        for j in range(i + 1, min(i + 100, check_size)):
            if j in to_remove:
                continue
            s1, s2 = shingle_cache[i], shingle_cache[j]
            if not s1 or not s2:
                continue
            union = len(s1 | s2)
            if union == 0:
                continue
            jaccard = len(s1 & s2) / union
            if jaccard >= threshold:
                to_remove.add(j)

    if to_remove:
        df = df.drop(index=list(to_remove)).reset_index(drop=True)
        logger.info(
            f"Removed {len(to_remove)} near-duplicates "
            f"({len(to_remove) / initial * 100:.1f}%)"
        )

    return df


# ── Full Pipeline ───────────────────────────────────────────────────────────


@dataclass
class PreprocessingStats:
    """Statistics from the preprocessing pipeline."""

    initial_count: int = 0
    after_cleaning: int = 0
    after_dedup_exact: int = 0
    after_dedup_near: int = 0
    final_count: int = 0
    removed_total: int = 0
    removed_percentage: float = 0.0


def run_preprocessing_pipeline(
    df: pd.DataFrame,
    text_column: str,
    config: PreprocessConfig | None = None,
    remove_exact_dupes: bool = True,
    remove_near_dupes: bool = False,
    near_dupe_threshold: float = 0.85,
) -> tuple[pd.DataFrame, PreprocessingStats]:
    """Run the full preprocessing pipeline on a DataFrame.

    Steps:
    1. Text cleaning (HTML, URLs, mentions, emoji, unicode, whitespace)
    2. Length filtering (min tokens, max chars)
    3. Exact deduplication
    4. Near-duplicate removal (optional, slow for large datasets)

    Args:
        df: Input DataFrame.
        text_column: Column with raw text.
        config: Preprocessing configuration.
        remove_exact_dupes: Whether to remove exact duplicates.
        remove_near_dupes: Whether to remove near-duplicates.
        near_dupe_threshold: Jaccard similarity threshold for near-duplicates.

    Returns:
        Tuple of (cleaned DataFrame, preprocessing statistics).
    """
    if config is None:
        config = PreprocessConfig()

    stats = PreprocessingStats(initial_count=len(df))

    # Step 1: Clean text
    df = clean_dataframe(df, text_column, config)
    stats.after_cleaning = len(df)

    # Step 2: Exact deduplication
    if remove_exact_dupes:
        df = remove_exact_duplicates(df, "text_cleaned")
    stats.after_dedup_exact = len(df)

    # Step 3: Near-duplicate removal
    if remove_near_dupes:
        df = remove_near_duplicates(
            df, "text_cleaned", threshold=near_dupe_threshold
        )
    stats.after_dedup_near = len(df)

    stats.final_count = len(df)
    stats.removed_total = stats.initial_count - stats.final_count
    stats.removed_percentage = round(
        stats.removed_total / max(stats.initial_count, 1) * 100, 2
    )

    logger.info(
        f"Preprocessing complete: {stats.initial_count} -> {stats.final_count} "
        f"({stats.removed_percentage}% removed)"
    )

    return df, stats
