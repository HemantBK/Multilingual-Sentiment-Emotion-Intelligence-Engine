"""Language detection using fastText lid.176.bin.

Provides fast (<1ms) language identification for 176 languages,
plus Hindi-English code-switching detection via script analysis.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from src.config.dataset_registry import Language
from src.config.settings import PROJECT_ROOT


@dataclass
class LanguageDetection:
    """Result of language detection on a single text."""

    language: str  # ISO 639-1 code (e.g., "en", "hi")
    confidence: float  # 0.0 to 1.0
    is_code_switched: bool  # True if Hindi-English code-mixing detected
    detected_scripts: dict[str, float]  # Script name -> fraction of text


# Unicode script ranges for code-switching detection
_DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
_LATIN_PATTERN = re.compile(r"[a-zA-Z]")
_CJK_PATTERN = re.compile(r"[\u4E00-\u9FFF\u3040-\u309F\u30A0-\u30FF]")
_ARABIC_PATTERN = re.compile(r"[\u0600-\u06FF]")

# Minimum fraction of characters in a script to count as "present"
_SCRIPT_THRESHOLD = 0.15


class LanguageDetector:
    """Detects language of text using fastText and script analysis.

    The detection pipeline:
    1. Analyze Unicode scripts to detect code-switching
    2. If code-switching detected (Devanagari + Latin), return "hi-en"
    3. Otherwise, use fastText lid.176.bin for language ID
    4. Map the fastText output to our supported language set
    """

    def __init__(self, model_path: str | Path | None = None):
        """Initialize the language detector.

        Args:
            model_path: Path to fastText lid.176.bin model.
                        Defaults to models/lid.176.bin in project root.
        """
        if model_path is None:
            model_path = PROJECT_ROOT / "models" / "lid.176.bin"

        self._model_path = Path(model_path)
        self._model = None  # Lazy-loaded

    def _load_model(self):
        """Lazy-load the fastText model."""
        if self._model is not None:
            return

        if not self._model_path.exists():
            raise FileNotFoundError(
                f"fastText model not found at {self._model_path}. "
                f"Run `python scripts/download_all.py` to download it."
            )

        import fasttext

        # Suppress fastText's warning about loading model with deprecated method
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model = fasttext.load_model(str(self._model_path))

    def detect_scripts(self, text: str) -> dict[str, float]:
        """Analyze Unicode script distribution in text.

        Returns:
            Dict mapping script names to fraction of characters in that script.
        """
        if not text:
            return {}

        # Count characters per script
        total_alpha = 0
        counts: dict[str, int] = {
            "latin": 0,
            "devanagari": 0,
            "cjk": 0,
            "arabic": 0,
        }

        for char in text:
            if _LATIN_PATTERN.match(char):
                counts["latin"] += 1
                total_alpha += 1
            elif _DEVANAGARI_PATTERN.match(char):
                counts["devanagari"] += 1
                total_alpha += 1
            elif _CJK_PATTERN.match(char):
                counts["cjk"] += 1
                total_alpha += 1
            elif _ARABIC_PATTERN.match(char):
                counts["arabic"] += 1
                total_alpha += 1

        if total_alpha == 0:
            return {}

        return {script: count / total_alpha for script, count in counts.items() if count > 0}

    def _is_code_switched(self, scripts: dict[str, float]) -> bool:
        """Detect Hindi-English code-switching from script distribution.

        Code-switching is detected when both Devanagari and Latin scripts
        are present above a threshold, indicating mixed Hindi-English text.
        """
        has_devanagari = scripts.get("devanagari", 0) >= _SCRIPT_THRESHOLD
        has_latin = scripts.get("latin", 0) >= _SCRIPT_THRESHOLD
        return has_devanagari and has_latin

    def _is_romanized_hinglish(self, text: str, fasttext_lang: str) -> bool:
        """Detect romanized Hinglish (Hindi written in Latin script).

        Uses common Hindi word patterns in Latin script as signals.
        """
        if fasttext_lang not in ("hi", "en"):
            return False

        # Common Hinglish words (romanized Hindi frequently mixed with English)
        hinglish_markers = {
            "hai", "hain", "nahi", "kya", "yeh", "woh", "toh", "bhi",
            "bahut", "accha", "kaise", "kab", "kaha", "kyun", "lekin",
            "aur", "ya", "mein", "ko", "ka", "ki", "ke", "se", "par",
            "tha", "thi", "the", "hoga", "hogi", "raha", "rahi",
            "bohot", "abhi", "sab", "kuch", "bilkul", "matlab",
        }

        words = set(text.lower().split())
        hindi_word_count = len(words & hinglish_markers)

        # If >= 3 Hindi markers found alongside English text, likely Hinglish
        return hindi_word_count >= 3

    def detect(self, text: str) -> LanguageDetection:
        """Detect the language of a text.

        Args:
            text: Input text to identify.

        Returns:
            LanguageDetection with language code, confidence, and script info.
        """
        if not text or not text.strip():
            return LanguageDetection(
                language="unknown",
                confidence=0.0,
                is_code_switched=False,
                detected_scripts={},
            )

        # Step 1: Analyze scripts
        scripts = self.detect_scripts(text)

        # Step 2: Check for Devanagari-Latin code-switching
        if self._is_code_switched(scripts):
            return LanguageDetection(
                language="hi-en",
                confidence=0.9,  # High confidence for script-mixing detection
                is_code_switched=True,
                detected_scripts=scripts,
            )

        # Step 3: Use fastText for language identification
        self._load_model()

        clean_text = text.replace("\n", " ").strip()
        predictions = self._model.predict(clean_text, k=2)
        labels, scores = predictions

        # fastText labels are like "__label__en"
        primary_lang = labels[0].replace("__label__", "")
        primary_conf = float(scores[0])

        # Step 4: Check for romanized Hinglish
        if self._is_romanized_hinglish(text, primary_lang):
            return LanguageDetection(
                language="hi-en",
                confidence=0.7,  # Lower confidence for romanized detection
                is_code_switched=True,
                detected_scripts=scripts,
            )

        # Step 5: Map to supported languages
        supported = {lang.value for lang in Language.monolingual()}
        if primary_lang not in supported:
            # Keep the detected language but note it's unsupported
            pass

        return LanguageDetection(
            language=primary_lang,
            confidence=primary_conf,
            is_code_switched=False,
            detected_scripts=scripts,
        )

    def detect_batch(self, texts: list[str]) -> list[LanguageDetection]:
        """Detect language for a batch of texts.

        Args:
            texts: List of input texts.

        Returns:
            List of LanguageDetection results.
        """
        return [self.detect(text) for text in texts]

    def is_supported(self, language: str) -> bool:
        """Check if a language code is in our supported set."""
        return language in Language.all_codes()
