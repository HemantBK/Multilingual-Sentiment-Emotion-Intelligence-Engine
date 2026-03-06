"""Bias auditing across languages using fairness metrics.

Computes group-level fairness metrics inspired by Fairlearn's MetricFrame.
Supports multiple sensitive attributes (language, emotion) and multiple
metrics (accuracy, F1, precision, recall).

Generates audit reports with disparity ratios and flags.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.evaluation.evaluator import (
    compute_accuracy,
    compute_precision_recall_f1,
)

logger = logging.getLogger(__name__)


# ── Metric Frame ──────────────────────────────────────────────────────────


@dataclass
class MetricResult:
    """Result for a single metric across groups."""

    metric_name: str
    overall: float = 0.0
    by_group: dict[str, float] = field(default_factory=dict)
    group_min: float = 0.0
    group_max: float = 0.0
    ratio: float = 0.0  # min/max ratio (1.0 = perfect parity)
    difference: float = 0.0  # max - min


@dataclass
class BiasAuditReport:
    """Full bias audit report across one sensitive attribute."""

    sensitive_feature: str
    num_samples: int = 0
    groups: list[str] = field(default_factory=list)
    group_sizes: dict[str, int] = field(default_factory=dict)
    metrics: dict[str, MetricResult] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        result = {
            "sensitive_feature": self.sensitive_feature,
            "num_samples": self.num_samples,
            "groups": self.groups,
            "group_sizes": self.group_sizes,
            "metrics": {},
            "flags": self.flags,
        }
        for name, mr in self.metrics.items():
            result["metrics"][name] = {
                "metric_name": mr.metric_name,
                "overall": mr.overall,
                "by_group": mr.by_group,
                "group_min": mr.group_min,
                "group_max": mr.group_max,
                "ratio": mr.ratio,
                "difference": mr.difference,
            }
        return result

    def save(self, path: str | Path) -> None:
        import json
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Bias audit saved to {path}")

    @classmethod
    def load(cls, path: str | Path) -> BiasAuditReport:
        import json
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        report = cls(
            sensitive_feature=data["sensitive_feature"],
            num_samples=data["num_samples"],
            groups=data["groups"],
            group_sizes=data["group_sizes"],
            flags=data.get("flags", []),
        )
        for name, md in data.get("metrics", {}).items():
            report.metrics[name] = MetricResult(
                metric_name=md["metric_name"],
                overall=md["overall"],
                by_group=md["by_group"],
                group_min=md["group_min"],
                group_max=md["group_max"],
                ratio=md["ratio"],
                difference=md["difference"],
            )
        return report


# ── Bias Auditor ──────────────────────────────────────────────────────────


class BiasAuditor:
    """Audits model predictions for bias across a sensitive attribute.

    Inspired by Fairlearn's MetricFrame. Computes per-group metrics
    and flags significant disparities.

    Args:
        disparity_threshold: Max acceptable gap between best and worst
            group. Gaps exceeding this are flagged.
        min_ratio_threshold: Min acceptable ratio (worst/best). Ratios
            below this are flagged. Default 0.8 (80% rule).
        min_group_size: Minimum samples per group to include in audit.
    """

    def __init__(
        self,
        disparity_threshold: float = 0.15,
        min_ratio_threshold: float = 0.8,
        min_group_size: int = 10,
    ):
        self.disparity_threshold = disparity_threshold
        self.min_ratio_threshold = min_ratio_threshold
        self.min_group_size = min_group_size

    def audit(
        self,
        y_true: list[int],
        y_pred: list[int],
        sensitive_features: list[str],
        num_classes: int | None = None,
    ) -> BiasAuditReport:
        """Run bias audit across groups defined by sensitive_features.

        Args:
            y_true: Ground truth labels.
            y_pred: Predicted labels.
            sensitive_features: Group membership per sample.
            num_classes: Number of classes for F1 computation.

        Returns:
            BiasAuditReport with per-group metrics and flags.
        """
        report = BiasAuditReport(
            sensitive_feature="language",
            num_samples=len(y_true),
        )

        # Identify groups
        unique_groups = sorted(set(sensitive_features))
        group_indices: dict[str, list[int]] = {}
        for g in unique_groups:
            indices = [i for i, sf in enumerate(sensitive_features) if sf == g]
            group_indices[g] = indices

        # Filter small groups
        valid_groups = {
            g: idx for g, idx in group_indices.items()
            if len(idx) >= self.min_group_size
        }

        report.groups = sorted(valid_groups.keys())
        report.group_sizes = {g: len(idx) for g, idx in valid_groups.items()}

        # Compute overall metrics
        overall_acc = compute_accuracy(y_true, y_pred)
        overall_prf = compute_precision_recall_f1(y_true, y_pred, num_classes)

        # Compute per-group accuracy
        acc_result = MetricResult(metric_name="accuracy", overall=round(overall_acc, 4))
        for g, idx in valid_groups.items():
            gt = [y_true[i] for i in idx]
            gp = [y_pred[i] for i in idx]
            acc_result.by_group[g] = round(compute_accuracy(gt, gp), 4)
        self._compute_disparity(acc_result)
        report.metrics["accuracy"] = acc_result

        # Compute per-group weighted F1
        f1_result = MetricResult(
            metric_name="weighted_f1",
            overall=overall_prf["weighted_f1"],
        )
        for g, idx in valid_groups.items():
            gt = [y_true[i] for i in idx]
            gp = [y_pred[i] for i in idx]
            prf = compute_precision_recall_f1(gt, gp, num_classes)
            f1_result.by_group[g] = prf["weighted_f1"]
        self._compute_disparity(f1_result)
        report.metrics["weighted_f1"] = f1_result

        # Compute per-group macro F1
        macro_result = MetricResult(
            metric_name="macro_f1",
            overall=overall_prf["macro_f1"],
        )
        for g, idx in valid_groups.items():
            gt = [y_true[i] for i in idx]
            gp = [y_pred[i] for i in idx]
            prf = compute_precision_recall_f1(gt, gp, num_classes)
            macro_result.by_group[g] = prf["macro_f1"]
        self._compute_disparity(macro_result)
        report.metrics["macro_f1"] = macro_result

        # Generate flags
        report.flags = self._generate_flags(report)

        return report

    def _compute_disparity(self, result: MetricResult) -> None:
        """Compute min, max, ratio, and difference for a MetricResult."""
        if not result.by_group:
            return

        values = list(result.by_group.values())
        result.group_min = round(min(values), 4)
        result.group_max = round(max(values), 4)
        result.difference = round(result.group_max - result.group_min, 4)
        result.ratio = (
            round(result.group_min / result.group_max, 4)
            if result.group_max > 0
            else 0.0
        )

    def _generate_flags(self, report: BiasAuditReport) -> list[str]:
        """Generate human-readable bias flags."""
        flags = []

        for metric_name, mr in report.metrics.items():
            if mr.difference > self.disparity_threshold:
                worst = min(mr.by_group, key=mr.by_group.get)
                best = max(mr.by_group, key=mr.by_group.get)
                flags.append(
                    f"HIGH_DISPARITY: {metric_name} gap={mr.difference:.3f} "
                    f"between {best} ({mr.by_group[best]:.3f}) "
                    f"and {worst} ({mr.by_group[worst]:.3f})"
                )

            if mr.ratio < self.min_ratio_threshold and mr.group_max > 0:
                flags.append(
                    f"LOW_RATIO: {metric_name} ratio={mr.ratio:.3f} "
                    f"(below {self.min_ratio_threshold} threshold)"
                )

        return flags

    def audit_multiple_tasks(
        self,
        tasks: dict[str, tuple[list[int], list[int]]],
        sensitive_features: list[str],
        num_classes_map: dict[str, int] | None = None,
    ) -> dict[str, BiasAuditReport]:
        """Audit multiple tasks at once.

        Args:
            tasks: Dict mapping task name to (y_true, y_pred) tuples.
            sensitive_features: Group membership per sample.
            num_classes_map: Optional dict mapping task name to num_classes.

        Returns:
            Dict mapping task name to BiasAuditReport.
        """
        results = {}
        for task_name, (y_true, y_pred) in tasks.items():
            nc = (num_classes_map or {}).get(task_name)
            report = self.audit(y_true, y_pred, sensitive_features, nc)
            report.sensitive_feature = f"language_{task_name}"
            results[task_name] = report

        return results
