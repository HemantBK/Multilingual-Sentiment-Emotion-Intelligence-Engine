"""Inference pipeline: language detection -> model routing -> prediction.

SentimentRouter orchestrates the full prediction pipeline:
1. Detect language using fastText
2. Route to appropriate model (main or code-switching adapter)
3. Run inference and return structured predictions

Supports both PyTorch and ONNX models.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


# ── Prediction Result ──────────────────────────────────────────────────────


@dataclass
class PredictionResult:
    """Structured prediction result from the sentiment pipeline."""

    text: str
    language: str
    language_confidence: float
    is_code_switched: bool

    # Sentiment
    sentiment_label: str  # "positive", "negative", "neutral"
    sentiment_confidence: float
    sentiment_probabilities: dict[str, float] = field(default_factory=dict)

    # Emotion (optional)
    emotion_label: str | None = None
    emotion_confidence: float | None = None
    emotion_probabilities: dict[str, float] | None = None

    # Metadata
    model_used: str = ""
    latency_ms: float = 0.0


SENTIMENT_LABELS = {0: "negative", 1: "neutral", 2: "positive"}
EMOTION_LABELS = {
    0: "anger", 1: "disgust", 2: "fear",
    3: "joy", 4: "sadness", 5: "surprise",
}


# ── Inference Engines ──────────────────────────────────────────────────────


class PyTorchInferenceEngine:
    """Run inference using a PyTorch multi-task model."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "cpu",
        max_length: int = 128,
    ):
        self._model_path = model_path
        self._device = device
        self._max_length = max_length
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        """Lazy-load model and tokenizer."""
        if self._model is not None:
            return

        import torch
        from transformers import AutoTokenizer
        from src.models.model import MultiTaskSentimentModel

        if self._model_path and Path(self._model_path).exists():
            self._model = MultiTaskSentimentModel.load(self._model_path)
        else:
            # Use default untrained model for testing
            self._model = MultiTaskSentimentModel()
            logger.warning("No trained model found, using untrained model.")

        self._model.to(self._device)
        self._model.eval()

        config_name = self._model.config.encoder_name
        self._tokenizer = AutoTokenizer.from_pretrained(config_name)

    def predict(
        self,
        texts: list[str],
        return_emotions: bool = True,
    ) -> list[dict]:
        """Run inference on a batch of texts.

        Args:
            texts: List of input texts.
            return_emotions: Whether to also predict emotions.

        Returns:
            List of dicts with predictions per text.
        """
        import torch

        self._load()

        encodings = self._tokenizer(
            texts,
            max_length=self._max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encodings["input_ids"].to(self._device)
        attention_mask = encodings["attention_mask"].to(self._device)

        with torch.no_grad():
            outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)

        # Sentiment
        sentiment_probs = torch.softmax(outputs["sentiment_logits"], dim=-1).cpu().numpy()
        sentiment_preds = np.argmax(sentiment_probs, axis=-1)

        results = []
        for i in range(len(texts)):
            result = {
                "sentiment_label": SENTIMENT_LABELS[int(sentiment_preds[i])],
                "sentiment_confidence": float(sentiment_probs[i][sentiment_preds[i]]),
                "sentiment_probabilities": {
                    SENTIMENT_LABELS[j]: float(sentiment_probs[i][j])
                    for j in range(len(SENTIMENT_LABELS))
                },
            }

            if return_emotions:
                emotion_probs = torch.softmax(outputs["emotion_logits"], dim=-1).cpu().numpy()
                emotion_preds = np.argmax(emotion_probs, axis=-1)
                result["emotion_label"] = EMOTION_LABELS[int(emotion_preds[i])]
                result["emotion_confidence"] = float(emotion_probs[i][emotion_preds[i]])
                result["emotion_probabilities"] = {
                    EMOTION_LABELS[j]: float(emotion_probs[i][j])
                    for j in range(len(EMOTION_LABELS))
                }

            results.append(result)

        return results

    @property
    def model_name(self) -> str:
        return "pytorch_multitask"


class ONNXInferenceEngine:
    """Run inference using an ONNX quantized model."""

    def __init__(
        self,
        model_path: str | Path,
        tokenizer_name: str = "FacebookAI/xlm-roberta-base",
        max_length: int = 128,
    ):
        self._model_path = Path(model_path)
        self._tokenizer_name = tokenizer_name
        self._max_length = max_length
        self._session = None
        self._tokenizer = None

    def _load(self) -> None:
        """Lazy-load ONNX session and tokenizer."""
        if self._session is not None:
            return

        import onnxruntime as ort
        from transformers import AutoTokenizer

        self._session = ort.InferenceSession(
            str(self._model_path),
            providers=["CPUExecutionProvider"],
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_name)

    def predict(
        self,
        texts: list[str],
        return_emotions: bool = True,
    ) -> list[dict]:
        """Run ONNX inference on texts."""
        self._load()

        encodings = self._tokenizer(
            texts,
            max_length=self._max_length,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )

        ort_inputs = {
            "input_ids": encodings["input_ids"].astype(np.int64),
            "attention_mask": encodings["attention_mask"].astype(np.int64),
        }

        ort_outputs = self._session.run(None, ort_inputs)

        # Assumes outputs: [sentiment_logits, emotion_logits]
        sentiment_logits = ort_outputs[0]

        def _softmax(x):
            e = np.exp(x - np.max(x, axis=-1, keepdims=True))
            return e / e.sum(axis=-1, keepdims=True)

        sentiment_probs = _softmax(sentiment_logits)
        sentiment_preds = np.argmax(sentiment_probs, axis=-1)

        results = []
        for i in range(len(texts)):
            result = {
                "sentiment_label": SENTIMENT_LABELS[int(sentiment_preds[i])],
                "sentiment_confidence": float(sentiment_probs[i][sentiment_preds[i]]),
                "sentiment_probabilities": {
                    SENTIMENT_LABELS[j]: float(sentiment_probs[i][j])
                    for j in range(len(SENTIMENT_LABELS))
                },
            }

            if return_emotions and len(ort_outputs) > 1:
                emotion_logits = ort_outputs[1]
                emotion_probs = _softmax(emotion_logits)
                emotion_preds = np.argmax(emotion_probs, axis=-1)
                result["emotion_label"] = EMOTION_LABELS[int(emotion_preds[i])]
                result["emotion_confidence"] = float(emotion_probs[i][emotion_preds[i]])
                result["emotion_probabilities"] = {
                    EMOTION_LABELS[j]: float(emotion_probs[i][j])
                    for j in range(len(EMOTION_LABELS))
                }

            results.append(result)

        return results

    @property
    def model_name(self) -> str:
        return "onnx_quantized"


# ── Sentiment Router ──────────────────────────────────────────────────────


class SentimentRouter:
    """Routes predictions based on detected language.

    Pipeline:
    1. Detect language with fastText
    2. If code-switched (hi-en), use code-switching model/adapter
    3. Otherwise, use main multi-task model
    4. Return structured PredictionResult

    Supports both PyTorch and ONNX backends.
    """

    def __init__(
        self,
        main_engine: PyTorchInferenceEngine | ONNXInferenceEngine | None = None,
        codeswitching_engine: PyTorchInferenceEngine | ONNXInferenceEngine | None = None,
        language_detector=None,
        confidence_threshold: float = 0.3,
    ):
        self._main_engine = main_engine
        self._cs_engine = codeswitching_engine
        self._detector = language_detector
        self._confidence_threshold = confidence_threshold

    def _get_detector(self):
        """Lazy-load language detector."""
        if self._detector is None:
            from src.data.language_detector import LanguageDetector
            self._detector = LanguageDetector()
        return self._detector

    def predict(
        self,
        text: str,
        return_emotions: bool = True,
    ) -> PredictionResult:
        """Run the full prediction pipeline on a single text.

        Args:
            text: Input text to analyze.
            return_emotions: Whether to predict emotions.

        Returns:
            PredictionResult with all predictions and metadata.
        """
        start_time = time.perf_counter()

        # Step 1: Language detection
        detector = self._get_detector()
        lang_result = detector.detect(text)

        # Step 2: Route to engine
        if lang_result.is_code_switched and self._cs_engine is not None:
            engine = self._cs_engine
        elif self._main_engine is not None:
            engine = self._main_engine
        else:
            # No engine available, return empty result
            return PredictionResult(
                text=text,
                language=lang_result.language,
                language_confidence=lang_result.confidence,
                is_code_switched=lang_result.is_code_switched,
                sentiment_label="neutral",
                sentiment_confidence=0.0,
                model_used="none",
                latency_ms=0.0,
            )

        # Step 3: Inference
        preds = engine.predict([text], return_emotions=return_emotions)[0]

        elapsed = (time.perf_counter() - start_time) * 1000

        return PredictionResult(
            text=text,
            language=lang_result.language,
            language_confidence=lang_result.confidence,
            is_code_switched=lang_result.is_code_switched,
            sentiment_label=preds["sentiment_label"],
            sentiment_confidence=preds["sentiment_confidence"],
            sentiment_probabilities=preds.get("sentiment_probabilities", {}),
            emotion_label=preds.get("emotion_label"),
            emotion_confidence=preds.get("emotion_confidence"),
            emotion_probabilities=preds.get("emotion_probabilities"),
            model_used=engine.model_name,
            latency_ms=round(elapsed, 2),
        )

    def predict_batch(
        self,
        texts: list[str],
        return_emotions: bool = True,
    ) -> list[PredictionResult]:
        """Run prediction on a batch of texts.

        Groups texts by detected language for efficient batched inference.

        Args:
            texts: List of input texts.
            return_emotions: Whether to predict emotions.

        Returns:
            List of PredictionResult in the same order as input.
        """
        start_time = time.perf_counter()
        detector = self._get_detector()

        # Detect languages
        lang_results = detector.detect_batch(texts)

        # Group by routing target
        main_indices = []
        cs_indices = []

        for i, lr in enumerate(lang_results):
            if lr.is_code_switched and self._cs_engine is not None:
                cs_indices.append(i)
            else:
                main_indices.append(i)

        # Run batched inference per engine
        results = [None] * len(texts)

        if main_indices and self._main_engine is not None:
            main_texts = [texts[i] for i in main_indices]
            main_preds = self._main_engine.predict(main_texts, return_emotions)
            for idx, pred in zip(main_indices, main_preds):
                results[idx] = (pred, self._main_engine.model_name)

        if cs_indices and self._cs_engine is not None:
            cs_texts = [texts[i] for i in cs_indices]
            cs_preds = self._cs_engine.predict(cs_texts, return_emotions)
            for idx, pred in zip(cs_indices, cs_preds):
                results[idx] = (pred, self._cs_engine.model_name)

        elapsed = (time.perf_counter() - start_time) * 1000
        per_item_ms = elapsed / max(len(texts), 1)

        # Build PredictionResults
        output = []
        for i, text in enumerate(texts):
            lr = lang_results[i]

            if results[i] is not None:
                pred, model_name = results[i]
                output.append(PredictionResult(
                    text=text,
                    language=lr.language,
                    language_confidence=lr.confidence,
                    is_code_switched=lr.is_code_switched,
                    sentiment_label=pred["sentiment_label"],
                    sentiment_confidence=pred["sentiment_confidence"],
                    sentiment_probabilities=pred.get("sentiment_probabilities", {}),
                    emotion_label=pred.get("emotion_label"),
                    emotion_confidence=pred.get("emotion_confidence"),
                    emotion_probabilities=pred.get("emotion_probabilities"),
                    model_used=model_name,
                    latency_ms=round(per_item_ms, 2),
                ))
            else:
                output.append(PredictionResult(
                    text=text,
                    language=lr.language,
                    language_confidence=lr.confidence,
                    is_code_switched=lr.is_code_switched,
                    sentiment_label="neutral",
                    sentiment_confidence=0.0,
                    model_used="none",
                    latency_ms=round(per_item_ms, 2),
                ))

        return output
