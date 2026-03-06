"""Tests for text cleaning and preprocessing pipeline."""

import pandas as pd
import pytest

from src.data.preprocess import (
    PreprocessConfig,
    PreprocessingStats,
    clean_dataframe,
    clean_text,
    count_tokens,
    decode_html_entities,
    normalize_unicode,
    normalize_whitespace,
    remove_emojis,
    remove_exact_duplicates,
    remove_html_tags,
    remove_near_duplicates,
    replace_mentions,
    replace_urls,
    run_preprocessing_pipeline,
    textify_emojis,
)


class TestReplaceUrls:
    def test_http_url(self):
        assert replace_urls("Check http://example.com out") == "Check [URL] out"

    def test_https_url(self):
        assert replace_urls("Visit https://foo.bar/path?q=1") == "Visit [URL]"

    def test_www_url(self):
        assert replace_urls("Go to www.example.com") == "Go to [URL]"

    def test_custom_token(self):
        result = replace_urls("See https://x.com", token="<LINK>")
        assert result == "See <LINK>"

    def test_no_urls(self):
        text = "Nothing to replace here"
        assert replace_urls(text) == text

    def test_multiple_urls(self):
        text = "A https://a.com B http://b.com"
        assert replace_urls(text) == "A [URL] B [URL]"


class TestReplaceMentions:
    def test_single_mention(self):
        assert replace_mentions("Hey @user1") == "Hey [USER]"

    def test_multiple_mentions(self):
        assert replace_mentions("@a and @b") == "[USER] and [USER]"

    def test_no_mentions(self):
        assert replace_mentions("No mention here") == "No mention here"

    def test_custom_token(self):
        assert replace_mentions("Hi @user", token="<M>") == "Hi <M>"


class TestHtmlHandling:
    def test_remove_tags(self):
        assert remove_html_tags("<p>Hello</p>") == "Hello"

    def test_nested_tags(self):
        assert remove_html_tags("<div><b>Hi</b></div>") == "Hi"

    def test_decode_entities(self):
        assert decode_html_entities("&amp; &lt; &gt;") == "& < >"

    def test_numeric_entities(self):
        assert decode_html_entities("&#39;") == "'"


class TestUnicode:
    def test_nfkc_normalization(self):
        # Full-width "Ａ" should be normalized to "A"
        assert normalize_unicode("\uff21", "NFKC") == "A"

    def test_nfc_normalization(self):
        # e + combining accent -> single character
        result = normalize_unicode("e\u0301", "NFC")
        assert len(result) == 1


class TestWhitespace:
    def test_collapse_spaces(self):
        assert normalize_whitespace("hello   world") == "hello world"

    def test_collapse_tabs_newlines(self):
        assert normalize_whitespace("hello\t\n world") == "hello world"


class TestEmojiHandling:
    def test_remove_emojis(self):
        result = remove_emojis("Great \U0001f600 stuff \U0001f44d")
        assert "\U0001f600" not in result
        assert "Great" in result

    def test_textify_emojis(self):
        result = textify_emojis("\U0001f600")
        assert ":" in result
        assert result != "\U0001f600"

    def test_no_emojis(self):
        text = "Plain text"
        assert remove_emojis(text) == text


class TestCountTokens:
    def test_basic(self):
        assert count_tokens("hello world foo") == 3

    def test_empty(self):
        assert count_tokens("") == 0

    def test_single(self):
        assert count_tokens("word") == 1


class TestCleanText:
    def test_default_config(self):
        text = "Check https://example.com @user <b>hello</b> &amp; world"
        result = clean_text(text)
        assert "[URL]" in result
        assert "[USER]" in result
        assert "<b>" not in result
        assert "&amp;" not in result
        assert "&" in result

    def test_custom_config(self):
        config = PreprocessConfig(replace_urls=False, replace_mentions=False)
        text = "https://x.com @user"
        result = clean_text(text, config)
        assert "https://x.com" in result
        assert "@user" in result

    def test_emoji_keep(self):
        config = PreprocessConfig(emoji_mode="keep")
        assert "\U0001f600" in clean_text("hi \U0001f600", config)

    def test_emoji_remove(self):
        config = PreprocessConfig(emoji_mode="remove")
        assert "\U0001f600" not in clean_text("hi \U0001f600", config)

    def test_non_string_input(self):
        assert clean_text(None) == ""
        assert clean_text(123) == ""

    def test_whitespace_normalization(self):
        result = clean_text("  hello   world  ")
        assert result == "hello world"


class TestCleanDataframe:
    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame({
            "text": [
                "Hello world! This is a test sentence.",
                "Short",  # Will be dropped (< 3 tokens)
                "Check https://example.com out now please",
                "Hello @user1 how are you doing today",
                None,  # Will be dropped
                "",  # Will be dropped
                "Another valid sentence with enough tokens.",
            ],
            "label": [0, 1, 2, 0, 1, 2, 0],
        })

    def test_creates_cleaned_column(self, sample_df):
        result = clean_dataframe(sample_df, "text")
        assert "text_cleaned" in result.columns

    def test_drops_null_texts(self, sample_df):
        result = clean_dataframe(sample_df, "text")
        assert result["text_cleaned"].isna().sum() == 0

    def test_drops_short_texts(self, sample_df):
        config = PreprocessConfig(min_token_count=3)
        result = clean_dataframe(sample_df, "text", config)
        for text in result["text_cleaned"]:
            assert count_tokens(text) >= 3

    def test_replaces_urls(self, sample_df):
        result = clean_dataframe(sample_df, "text")
        url_rows = result[result["text_cleaned"].str.contains(r"\[URL\]", regex=True)]
        assert len(url_rows) > 0

    def test_preserves_valid_rows(self, sample_df):
        result = clean_dataframe(sample_df, "text")
        # Should keep the valid rows
        assert len(result) >= 3


class TestRemoveExactDuplicates:
    def test_removes_duplicates(self):
        df = pd.DataFrame({
            "text_cleaned": ["hello", "world", "hello", "foo"],
            "label": [0, 1, 0, 2],
        })
        result = remove_exact_duplicates(df)
        assert len(result) == 3

    def test_no_duplicates(self):
        df = pd.DataFrame({
            "text_cleaned": ["a", "b", "c"],
        })
        result = remove_exact_duplicates(df)
        assert len(result) == 3


class TestRemoveNearDuplicates:
    def test_finds_near_duplicates(self):
        df = pd.DataFrame({
            "text_cleaned": [
                "This is a great movie and I loved it very much",
                "This is a great movie and I loved it very much!",  # near-dupe
                "Totally different sentence about something else entirely",
                "Another unique text that is completely different from others",
            ],
        })
        result = remove_near_duplicates(df, threshold=0.85)
        assert len(result) < len(df)

    def test_preserves_unique_texts(self):
        df = pd.DataFrame({
            "text_cleaned": [
                "The quick brown fox jumps over the lazy dog",
                "A completely unrelated sentence about coding",
                "Machine learning is a fascinating field of study",
            ],
        })
        result = remove_near_duplicates(df, threshold=0.85)
        assert len(result) == 3

    def test_single_row(self):
        df = pd.DataFrame({"text_cleaned": ["hello"]})
        result = remove_near_duplicates(df)
        assert len(result) == 1


class TestPreprocessingPipeline:
    def test_full_pipeline(self):
        df = pd.DataFrame({
            "text": [
                "Hello world! This is a great test.",
                "Another sentence with @user mention.",
                "Visit https://example.com for more info today.",
                "Hello world! This is a great test.",  # Exact duplicate
                "Short",  # Too short
            ],
            "label": [0, 1, 2, 0, 1],
        })
        result, stats = run_preprocessing_pipeline(df, "text")
        assert isinstance(stats, PreprocessingStats)
        assert stats.initial_count == 5
        assert stats.final_count < 5  # Some rows removed
        assert "text_cleaned" in result.columns

    def test_stats_tracking(self):
        df = pd.DataFrame({
            "text": ["Valid sentence with enough words." for _ in range(10)],
            "label": list(range(10)),
        })
        _, stats = run_preprocessing_pipeline(df, "text")
        assert stats.initial_count == 10
        assert stats.after_cleaning == 10
        # All duplicates except one
        assert stats.after_dedup_exact == 1


class TestPreprocessConfig:
    def test_default_config(self):
        config = PreprocessConfig()
        assert config.replace_urls is True
        assert config.emoji_mode == "keep"
        assert config.min_token_count == 3

    def test_from_yaml(self):
        config = PreprocessConfig.from_yaml()
        assert config.replace_urls is True
        assert config.url_token == "[URL]"
        assert config.unicode_normalization == "NFKC"

    def test_from_missing_yaml(self, tmp_path):
        config = PreprocessConfig.from_yaml(tmp_path / "nonexistent.yaml")
        # Falls back to defaults
        assert config.replace_urls is True
