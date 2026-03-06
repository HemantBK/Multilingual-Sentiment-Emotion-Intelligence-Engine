"""Tokenizer utilities for multi-task and LoRA models.

Provides helpers for tokenizer management, special token handling,
and dataset collation for training. Supports both the main XLM-RoBERTa
tokenizer and the HingBERT tokenizer for code-switching.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


# ── Tokenizer Configuration ───────────────────────────────────────────────


@dataclass
class TokenizerConfig:
    """Configuration for tokenizer setup."""

    model_name: str = "FacebookAI/xlm-roberta-base"
    max_length: int = 128
    padding: str = "max_length"
    truncation: bool = True
    add_special_tokens: bool = True


def get_tokenizer(config: TokenizerConfig | None = None):
    """Get a HuggingFace tokenizer with the specified configuration.

    Args:
        config: Tokenizer configuration. Uses XLM-R defaults if None.

    Returns:
        HuggingFace AutoTokenizer instance.
    """
    from transformers import AutoTokenizer

    if config is None:
        config = TokenizerConfig()

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    return tokenizer


# ── Multi-Task Dataset ─────────────────────────────────────────────────────


class MultiTaskDataset(Dataset):
    """PyTorch Dataset for multi-task sentiment + emotion training.

    Wraps a HuggingFace Dataset (or dict of tensors) to provide
    properly formatted batches for the multi-task model.

    Attributes:
        input_ids: Tokenized input IDs.
        attention_mask: Attention mask.
        sentiment_labels: Sentiment labels (0/1/2), or -1 if missing.
        emotion_labels: Emotion labels (0-5), or -1 if missing.
    """

    def __init__(
        self,
        input_ids: list | np.ndarray,
        attention_mask: list | np.ndarray,
        sentiment_labels: list | np.ndarray | None = None,
        emotion_labels: list | np.ndarray | None = None,
    ):
        self.input_ids = np.array(input_ids)
        self.attention_mask = np.array(attention_mask)

        if sentiment_labels is not None:
            self.sentiment_labels = np.array(sentiment_labels)
        else:
            self.sentiment_labels = np.full(len(input_ids), -1)

        if emotion_labels is not None:
            self.emotion_labels = np.array(emotion_labels)
        else:
            self.emotion_labels = np.full(len(input_ids), -1)

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "sentiment_labels": torch.tensor(self.sentiment_labels[idx], dtype=torch.long),
            "emotion_labels": torch.tensor(self.emotion_labels[idx], dtype=torch.long),
        }

    @classmethod
    def from_hf_dataset(cls, hf_dataset) -> MultiTaskDataset:
        """Create from a HuggingFace Dataset with tokenized columns.

        Expected columns: input_ids, attention_mask,
        and optionally sentiment_label, emotion_label.
        """
        input_ids = hf_dataset["input_ids"]
        attention_mask = hf_dataset["attention_mask"]

        sentiment_labels = None
        if "sentiment_label" in hf_dataset.column_names:
            sentiment_labels = hf_dataset["sentiment_label"]

        emotion_labels = None
        if "emotion_label" in hf_dataset.column_names:
            emotion_labels = hf_dataset["emotion_label"]

        return cls(
            input_ids=input_ids,
            attention_mask=attention_mask,
            sentiment_labels=sentiment_labels,
            emotion_labels=emotion_labels,
        )


# ── Data Collator ──────────────────────────────────────────────────────────


class MultiTaskCollator:
    """Custom collator for multi-task training batches.

    Handles:
    - Stacking input tensors
    - Masking missing labels (sentiment or emotion) with -1
    - Creating loss masks for each task
    """

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        batch = {
            "input_ids": torch.stack([f["input_ids"] for f in features]),
            "attention_mask": torch.stack([f["attention_mask"] for f in features]),
        }

        if "sentiment_labels" in features[0]:
            sentiment_labels = torch.stack([f["sentiment_labels"] for f in features])
            batch["sentiment_labels"] = sentiment_labels
            # Mask: True where label is valid (not -1)
            batch["sentiment_mask"] = (sentiment_labels != -1)

        if "emotion_labels" in features[0]:
            emotion_labels = torch.stack([f["emotion_labels"] for f in features])
            batch["emotion_labels"] = emotion_labels
            batch["emotion_mask"] = (emotion_labels != -1)

        return batch


# ── Tokenization Helpers ───────────────────────────────────────────────────


def analyze_tokenizer_coverage(
    texts: list[str],
    tokenizer_name: str = "FacebookAI/xlm-roberta-base",
    max_length: int = 128,
) -> dict[str, Any]:
    """Analyze how well a tokenizer covers a set of texts.

    Reports on unknown token rates, sequence length distribution,
    and truncation statistics.

    Args:
        texts: List of text strings.
        tokenizer_name: HuggingFace tokenizer name.
        max_length: Max sequence length for truncation analysis.

    Returns:
        Dict with coverage statistics.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Tokenize without truncation to see true lengths
    encodings = tokenizer(texts, truncation=False, padding=False)

    lengths = [len(ids) for ids in encodings["input_ids"]]
    unk_id = tokenizer.unk_token_id

    # Count unknown tokens
    total_tokens = sum(lengths)
    unk_count = 0
    if unk_id is not None:
        for ids in encodings["input_ids"]:
            unk_count += ids.count(unk_id)

    truncated = sum(1 for l in lengths if l > max_length)

    return {
        "tokenizer_name": tokenizer_name,
        "vocab_size": tokenizer.vocab_size,
        "num_texts": len(texts),
        "total_tokens": total_tokens,
        "avg_tokens": float(np.mean(lengths)),
        "median_tokens": float(np.median(lengths)),
        "max_tokens": int(max(lengths)) if lengths else 0,
        "min_tokens": int(min(lengths)) if lengths else 0,
        "unk_token_count": unk_count,
        "unk_rate": round(unk_count / max(total_tokens, 1) * 100, 4),
        "truncated_count": truncated,
        "truncation_rate": round(truncated / max(len(texts), 1) * 100, 2),
        "max_length": max_length,
    }


def get_label_weights_tensor(
    class_weights: dict[int, float],
    num_classes: int,
) -> torch.Tensor:
    """Convert class weight dict to a PyTorch tensor for loss weighting.

    Args:
        class_weights: Dict mapping class index to weight.
        num_classes: Total number of classes.

    Returns:
        Float tensor of shape (num_classes,).
    """
    weights = torch.ones(num_classes)
    for cls_idx, weight in class_weights.items():
        if 0 <= cls_idx < num_classes:
            weights[cls_idx] = weight
    return weights
