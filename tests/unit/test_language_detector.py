"""Tests for the language detector module.

Note: Tests that require the fastText model are marked with @pytest.mark.slow.
Unit tests here focus on script detection and code-switching logic.
"""

import pytest

from src.data.language_detector import LanguageDetector


@pytest.fixture
def detector():
    """Create a LanguageDetector instance (without loading fastText model)."""
    return LanguageDetector()


class TestScriptDetection:
    def test_latin_only(self, detector):
        scripts = detector.detect_scripts("Hello world this is English text")
        assert "latin" in scripts
        assert scripts["latin"] > 0.9
        assert "devanagari" not in scripts

    def test_devanagari_only(self, detector):
        scripts = detector.detect_scripts("\u092f\u0939 \u0939\u093f\u0902\u0926\u0940 \u092a\u093e\u0920 \u0939\u0948")
        assert "devanagari" in scripts
        assert scripts["devanagari"] > 0.9

    def test_cjk_japanese(self, detector):
        scripts = detector.detect_scripts("\u3053\u308c\u306f\u65e5\u672c\u8a9e\u306e\u30c6\u30b9\u30c8\u3067\u3059")
        assert "cjk" in scripts
        assert scripts["cjk"] > 0.9

    def test_mixed_devanagari_latin(self, detector):
        # Hinglish: Devanagari + Latin
        scripts = detector.detect_scripts("\u092f\u0939 movie \u092c\u0939\u0941\u0924 amazing \u0939\u0948")
        assert "devanagari" in scripts
        assert "latin" in scripts

    def test_empty_text(self, detector):
        scripts = detector.detect_scripts("")
        assert scripts == {}

    def test_numbers_and_punctuation_ignored(self, detector):
        scripts = detector.detect_scripts("123 !!! ???")
        assert scripts == {}


class TestCodeSwitchingDetection:
    def test_devanagari_latin_mix_is_code_switched(self, detector):
        # Text with both Devanagari and Latin characters
        result = detector._is_code_switched({"devanagari": 0.4, "latin": 0.6})
        assert result is True

    def test_pure_latin_is_not_code_switched(self, detector):
        result = detector._is_code_switched({"latin": 1.0})
        assert result is False

    def test_pure_devanagari_is_not_code_switched(self, detector):
        result = detector._is_code_switched({"devanagari": 1.0})
        assert result is False

    def test_below_threshold_not_code_switched(self, detector):
        # Latin below threshold
        result = detector._is_code_switched({"devanagari": 0.9, "latin": 0.1})
        assert result is False


class TestRomanizedHinglish:
    def test_detects_romanized_hinglish(self, detector):
        text = "Yeh bahut accha hai bhi lekin nahi aur kya"
        assert detector._is_romanized_hinglish(text, "hi") is True

    def test_plain_english_not_hinglish(self, detector):
        text = "This is a perfectly normal English sentence"
        assert detector._is_romanized_hinglish(text, "en") is False

    def test_few_markers_not_enough(self, detector):
        text = "This has hai but nothing else"
        assert detector._is_romanized_hinglish(text, "en") is False

    def test_non_hindi_english_returns_false(self, detector):
        text = "Yeh bahut accha hai"
        assert detector._is_romanized_hinglish(text, "fr") is False


class TestDetect:
    def test_empty_text(self, detector):
        result = detector.detect("")
        assert result.language == "unknown"
        assert result.confidence == 0.0
        assert result.is_code_switched is False

    def test_whitespace_only(self, detector):
        result = detector.detect("   \n  ")
        assert result.language == "unknown"

    def test_devanagari_latin_mix_detected_as_hinglish(self, detector):
        # This should be caught by script analysis BEFORE fastText
        text = "\u092f\u0939 movie \u092c\u0939\u0941\u0924 amazing \u0939\u0948 really \u0905\u091a\u094d\u091b\u0940"
        result = detector.detect(text)
        assert result.language == "hi-en"
        assert result.is_code_switched is True
        assert result.confidence >= 0.7


class TestDetectBatch:
    def test_batch_with_empty_texts(self, detector):
        """Test batch detection with texts that don't require fastText model."""
        texts = [
            "",
            "   ",
            # Devanagari+Latin mix is detected by script analysis, no fastText needed
            "\u092f\u0939 movie \u092c\u0939\u0941\u0924 amazing \u0939\u0948 really \u0905\u091a\u094d\u091b\u0940",
        ]
        results = detector.detect_batch(texts)
        assert len(results) == 3
        assert results[0].language == "unknown"
        assert results[1].language == "unknown"
        assert results[2].language == "hi-en"


class TestIsSupported:
    def test_supported_languages(self, detector):
        for lang in ["en", "hi", "es", "fr", "ja", "hi-en"]:
            assert detector.is_supported(lang) is True

    def test_unsupported_language(self, detector):
        assert detector.is_supported("zh") is False
        assert detector.is_supported("de") is False
