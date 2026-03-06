"""Disaggregated evaluation: per-language and per-class metrics.

Computes accuracy, precision, recall, F1 (macro/weighted), and confusion
matrices for each task.  All metrics are broken down by language so we can
detect performance disparities across locales.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


# ── Metric helpers (sklearn-free) ─────────────────────────────────────────


def _safe_div(a: float, b: float) -> float:
    return a / b if b > 0 else 0.0


def compute_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    if not y_true:
        return 0.0
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def compute_precision_recall_f1(
    y_true: list[int],
    y_pred: list[int],
    num_classes: int | None = None,
) -> dict[str, dict[int, float]]:
    """Per-class precision, recall, F1 and macro/weighted averages."""
    if not y_true:
        return {"precision": {}, "recall": {}, "f1": {}, "support": {},
                "macro_f1": 0.0, "weighted_f1": 0.0}

    classes = sorted(set(y_true) | set(y_pred))
    if num_classes is not None:
        classes = list(range(num_classes))

    per_class: dict[str, dict[int, float]] = {
        "precision": {}, "recall": {}, "f1": {}, "support": {},
    }

    total_support = len(y_true)

    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        support = sum(1 for t in y_true if t == c)

        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * prec * rec, prec + rec)

        per_class["precision"][c] = round(prec, 4)
        per_class["recall"][c] = round(rec, 4)
        per_class["f1"][c] = round(f1, 4)
        per_class["support"][c] = support

    # Macro average (unweighted mean of per-class)
    macro_f1 = np.mean([per_class["f1"][c] for c in classes]) if classes else 0.0

    # Weighted average (weighted by support)
    weighted_f1 = (
        sum(per_class["f1"][c] * per_class["support"][c] for c in classes)
        / total_support
    ) if total_support > 0 else 0.0

    per_class["macro_f1"] = round(float(macro_f1), 4)
    per_class["weighted_f1"] = round(float(weighted_f1), 4)

    return per_class


def compute_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    num_classes: int | None = None,
) -> list[list[int]]:
    """Row = true, column = predicted."""
    if not y_true:
        return []
    classes = sorted(set(y_true) | set(y_pred))
    if num_classes is not None:
        classes = list(range(num_classes))

    idx = {c: i for i, c in enumerate(classes)}
    n = len(classes)
    matrix = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            matrix[idx[t]][idx[p]] += 1
    return matrix


# ── Evaluation Result ─────────────────────────────────────────────────────


@dataclass
class TaskEvaluation:
    """Evaluation results for one task (sentiment or emotion)."""

    task_name: str
    num_samples: int = 0
    accuracy: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0
    per_class_metrics: dict = field(default_factory=dict)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    label_names: list[str] = field(default_factory=list)


@dataclass
class LanguageEvaluation:
    """Evaluation results for a single language."""

    language: str
    num_samples: int = 0
    sentiment: TaskEvaluation | None = None
    emotion: TaskEvaluation | None = None


@dataclass
class EvaluationReport:
    """Full disaggregated evaluation report."""

    overall_sentiment: TaskEvaluation | None = None
    overall_emotion: TaskEvaluation | None = None
    per_language: dict[str, LanguageEvaluation] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize to dict for JSON output."""
        result = {}
        if self.overall_sentiment:
            result["overall_sentiment"] = _task_eval_to_dict(self.overall_sentiment)
        if self.overall_emotion:
            result["overall_emotion"] = _task_eval_to_dict(self.overall_emotion)
        result["per_language"] = {}
        for lang, lang_eval in self.per_language.items():
            entry = {"language": lang, "num_samples": lang_eval.num_samples}
            if lang_eval.sentiment:
                entry["sentiment"] = _task_eval_to_dict(lang_eval.sentiment)
            if lang_eval.emotion:
                entry["emotion"] = _task_eval_to_dict(lang_eval.emotion)
            result["per_language"][lang] = entry
        return result

    def save(self, path: str | Path) -> None:
        import json
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Evaluation report saved to {path}")


def _task_eval_to_dict(te: TaskEvaluation) -> dict:
    return {
        "task_name": te.task_name,
        "num_samples": te.num_samples,
        "accuracy": te.accuracy,
        "macro_f1": te.macro_f1,
        "weighted_f1": te.weighted_f1,
        "per_class_metrics": {
            k: (
                {str(ck): cv for ck, cv in v.items()} if isinstance(v, dict) else v
            )
            for k, v in te.per_class_metrics.items()
        },
        "confusion_matrix": te.confusion_matrix,
        "label_names": te.label_names,
    }


# ── Evaluator ─────────────────────────────────────────────────────────────


SENTIMENT_LABELS = ["negative", "neutral", "positive"]
EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]


class MultiTaskEvaluator:
    """Evaluates a multi-task model with disaggregated per-language metrics.

    Args:
        sentiment_labels: List of sentiment label names.
        emotion_labels: List of emotion label names.
    """

    def __init__(
        self,
        sentiment_labels: list[str] | None = None,
        emotion_labels: list[str] | None = None,
    ):
        self.sentiment_labels = sentiment_labels or SENTIMENT_LABELS
        self.emotion_labels = emotion_labels or EMOTION_LABELS

    def evaluate_task(
        self,
        y_true: list[int],
        y_pred: list[int],
        task_name: str,
        label_names: list[str],
    ) -> TaskEvaluation:
        """Evaluate a single task."""
        num_classes = len(label_names)
        metrics = compute_precision_recall_f1(y_true, y_pred, num_classes=num_classes)
        cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)

        return TaskEvaluation(
            task_name=task_name,
            num_samples=len(y_true),
            accuracy=round(compute_accuracy(y_true, y_pred), 4),
            macro_f1=metrics["macro_f1"],
            weighted_f1=metrics["weighted_f1"],
            per_class_metrics=metrics,
            confusion_matrix=cm,
            label_names=label_names,
        )

    def evaluate(
        self,
        sentiment_true: list[int] | None = None,
        sentiment_pred: list[int] | None = None,
        emotion_true: list[int] | None = None,
        emotion_pred: list[int] | None = None,
        languages: list[str] | None = None,
    ) -> EvaluationReport:
        """Run full disaggregated evaluation.

        Args:
            sentiment_true: Ground truth sentiment labels.
            sentiment_pred: Predicted sentiment labels.
            emotion_true: Ground truth emotion labels.
            emotion_pred: Predicted emotion labels.
            languages: Language tag per sample (for disaggregation).

        Returns:
            EvaluationReport with overall and per-language metrics.
        """
        report = EvaluationReport()

        # Overall sentiment
        if sentiment_true is not None and sentiment_pred is not None:
            report.overall_sentiment = self.evaluate_task(
                sentiment_true, sentiment_pred,
                "sentiment", self.sentiment_labels,
            )

        # Overall emotion
        if emotion_true is not None and emotion_pred is not None:
            report.overall_emotion = self.evaluate_task(
                emotion_true, emotion_pred,
                "emotion", self.emotion_labels,
            )

        # Per-language disaggregation
        if languages is not None:
            unique_langs = sorted(set(languages))
            for lang in unique_langs:
                indices = [i for i, l in enumerate(languages) if l == lang]
                lang_eval = LanguageEvaluation(
                    language=lang,
                    num_samples=len(indices),
                )

                if sentiment_true is not None and sentiment_pred is not None:
                    st = [sentiment_true[i] for i in indices]
                    sp = [sentiment_pred[i] for i in indices]
                    lang_eval.sentiment = self.evaluate_task(
                        st, sp, "sentiment", self.sentiment_labels,
                    )

                if emotion_true is not None and emotion_pred is not None:
                    et = [emotion_true[i] for i in indices]
                    ep = [emotion_pred[i] for i in indices]
                    lang_eval.emotion = self.evaluate_task(
                        et, ep, "emotion", self.emotion_labels,
                    )

                report.per_language[lang] = lang_eval

        return report

    def compute_disparity(
        self,
        report: EvaluationReport,
        metric: str = "weighted_f1",
        task: str = "sentiment",
    ) -> dict:
        """Compute performance disparity across languages.

        Args:
            report: Evaluation report with per-language results.
            metric: Which metric to compare (accuracy, macro_f1, weighted_f1).
            task: Which task (sentiment or emotion).

        Returns:
            Dict with min/max/gap/languages for the given metric.
        """
        scores = {}
        for lang, lang_eval in report.per_language.items():
            task_eval = getattr(lang_eval, task, None)
            if task_eval is not None:
                scores[lang] = getattr(task_eval, metric, 0.0)

        if not scores:
            return {"min": 0.0, "max": 0.0, "gap": 0.0, "scores": {}}

        min_lang = min(scores, key=scores.get)
        max_lang = max(scores, key=scores.get)

        return {
            "min": scores[min_lang],
            "min_language": min_lang,
            "max": scores[max_lang],
            "max_language": max_lang,
            "gap": round(scores[max_lang] - scores[min_lang], 4),
            "scores": scores,
        }
