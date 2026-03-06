"""Multi-task sentiment + emotion model architecture.

Shared XLM-RoBERTa encoder with two classification heads:
- Sentiment head: 3-class (negative, neutral, positive)
- Emotion head: 6-class Ekman emotions

Supports:
- Discriminative learning rates (lower for encoder, higher for heads)
- Gradual unfreezing (freeze encoder for first N epochs)
- Multi-task loss weighting: L = alpha * L_sentiment + (1-alpha) * L_emotion
- Label masking for samples missing one task's labels (use -1)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

logger = logging.getLogger(__name__)


# ── Configuration ──────────────────────────────────────────────────────────


@dataclass
class MultiTaskConfig:
    """Configuration for the multi-task model."""

    encoder_name: str = "FacebookAI/xlm-roberta-base"
    encoder_hidden_size: int = 768

    # Sentiment head
    sentiment_hidden_size: int = 256
    sentiment_num_classes: int = 3
    sentiment_dropout: float = 0.3

    # Emotion head
    emotion_hidden_size: int = 256
    emotion_num_classes: int = 6
    emotion_dropout: float = 0.3

    # Loss weighting
    sentiment_loss_weight: float = 0.7
    emotion_loss_weight: float = 0.3

    # Training
    freeze_encoder: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> MultiTaskConfig:
        """Load from training YAML config."""
        import yaml

        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        model_cfg = raw.get("model", {})
        training_cfg = raw.get("training", {})

        return cls(
            encoder_name=model_cfg.get("encoder", cls.encoder_name),
            encoder_hidden_size=model_cfg.get("encoder_hidden_size", 768),
            sentiment_hidden_size=model_cfg.get("sentiment_head", {}).get("hidden_size", 256),
            sentiment_num_classes=model_cfg.get("sentiment_head", {}).get("num_classes", 3),
            sentiment_dropout=model_cfg.get("sentiment_head", {}).get("dropout", 0.3),
            emotion_hidden_size=model_cfg.get("emotion_head", {}).get("hidden_size", 256),
            emotion_num_classes=model_cfg.get("emotion_head", {}).get("num_classes", 6),
            emotion_dropout=model_cfg.get("emotion_head", {}).get("dropout", 0.3),
            sentiment_loss_weight=training_cfg.get("sentiment_loss_weight", 0.7),
            emotion_loss_weight=training_cfg.get("emotion_loss_weight", 0.3),
        )


# ── Classification Head ───────────────────────────────────────────────────


class ClassificationHead(nn.Module):
    """Single classification head with hidden layer, dropout, and output."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_classes: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.dense = nn.Linear(input_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.output(x)
        return x


# ── Multi-Task Model ──────────────────────────────────────────────────────


class MultiTaskSentimentModel(nn.Module):
    """Multi-task model with shared encoder and two heads.

    Architecture:
        Input -> XLM-RoBERTa Encoder -> [CLS] pooling ->
            -> Sentiment Head -> 3-class logits
            -> Emotion Head -> 6-class logits

    Loss:
        L = alpha * CE(sentiment) + (1-alpha) * CE(emotion)
        Labels set to -1 are masked and don't contribute to loss.
    """

    def __init__(self, config: MultiTaskConfig | None = None):
        super().__init__()

        if config is None:
            config = MultiTaskConfig()

        self.config = config

        # Shared encoder
        self.encoder = AutoModel.from_pretrained(config.encoder_name)

        # Classification heads
        self.sentiment_head = ClassificationHead(
            input_size=config.encoder_hidden_size,
            hidden_size=config.sentiment_hidden_size,
            num_classes=config.sentiment_num_classes,
            dropout=config.sentiment_dropout,
        )

        self.emotion_head = ClassificationHead(
            input_size=config.encoder_hidden_size,
            hidden_size=config.emotion_hidden_size,
            num_classes=config.emotion_num_classes,
            dropout=config.emotion_dropout,
        )

        # Loss weights
        self.sentiment_loss_weight = config.sentiment_loss_weight
        self.emotion_loss_weight = config.emotion_loss_weight

        # Optionally freeze encoder
        if config.freeze_encoder:
            self.freeze_encoder()

    def freeze_encoder(self) -> None:
        """Freeze encoder parameters (for gradual unfreezing)."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        logger.info("Encoder parameters frozen.")

    def unfreeze_encoder(self) -> None:
        """Unfreeze encoder parameters."""
        for param in self.encoder.parameters():
            param.requires_grad = True
        logger.info("Encoder parameters unfrozen.")

    def get_parameter_groups(
        self,
        encoder_lr: float = 2e-5,
        head_lr: float = 5e-4,
        weight_decay: float = 0.01,
    ) -> list[dict]:
        """Get parameter groups with discriminative learning rates.

        Args:
            encoder_lr: Learning rate for encoder layers.
            head_lr: Learning rate for classification heads.
            weight_decay: Weight decay for regularization.

        Returns:
            List of parameter group dicts for optimizer.
        """
        # Encoder parameters (lower LR)
        encoder_params = []
        encoder_params_no_decay = []
        for name, param in self.encoder.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "LayerNorm" in name:
                encoder_params_no_decay.append(param)
            else:
                encoder_params.append(param)

        # Head parameters (higher LR)
        head_params = []
        head_params_no_decay = []
        for head in [self.sentiment_head, self.emotion_head]:
            for name, param in head.named_parameters():
                if "bias" in name:
                    head_params_no_decay.append(param)
                else:
                    head_params.append(param)

        return [
            {"params": encoder_params, "lr": encoder_lr, "weight_decay": weight_decay},
            {"params": encoder_params_no_decay, "lr": encoder_lr, "weight_decay": 0.0},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
            {"params": head_params_no_decay, "lr": head_lr, "weight_decay": 0.0},
        ]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sentiment_labels: torch.Tensor | None = None,
        emotion_labels: torch.Tensor | None = None,
        sentiment_mask: torch.Tensor | None = None,
        emotion_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass with optional multi-task loss computation.

        Args:
            input_ids: Token IDs [batch, seq_len].
            attention_mask: Attention mask [batch, seq_len].
            sentiment_labels: Sentiment labels [batch] (optional, -1 = ignore).
            emotion_labels: Emotion labels [batch] (optional, -1 = ignore).
            sentiment_mask: Boolean mask [batch] - True where sentiment label is valid.
            emotion_mask: Boolean mask [batch] - True where emotion label is valid.

        Returns:
            Dict with sentiment_logits, emotion_logits, and optionally loss.
        """
        # Encode
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0, :]  # [CLS] token

        # Head predictions
        sentiment_logits = self.sentiment_head(pooled)
        emotion_logits = self.emotion_head(pooled)

        result: dict[str, torch.Tensor] = {
            "sentiment_logits": sentiment_logits,
            "emotion_logits": emotion_logits,
        }

        # Compute loss if labels provided
        total_loss = torch.tensor(0.0, device=input_ids.device)
        has_loss = False

        if sentiment_labels is not None:
            # Create mask from labels if not provided
            if sentiment_mask is None:
                sentiment_mask = sentiment_labels != -1

            if sentiment_mask.any():
                masked_logits = sentiment_logits[sentiment_mask]
                masked_labels = sentiment_labels[sentiment_mask]
                sentiment_loss = F.cross_entropy(masked_logits, masked_labels)
                total_loss = total_loss + self.sentiment_loss_weight * sentiment_loss
                result["sentiment_loss"] = sentiment_loss
                has_loss = True

        if emotion_labels is not None:
            if emotion_mask is None:
                emotion_mask = emotion_labels != -1

            if emotion_mask.any():
                masked_logits = emotion_logits[emotion_mask]
                masked_labels = emotion_labels[emotion_mask]
                emotion_loss = F.cross_entropy(masked_logits, masked_labels)
                total_loss = total_loss + self.emotion_loss_weight * emotion_loss
                result["emotion_loss"] = emotion_loss
                has_loss = True

        if has_loss:
            result["loss"] = total_loss

        return result

    def predict_sentiment(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict sentiment only (for inference).

        Returns:
            Dict with predicted class, probabilities, and confidence.
        """
        self.eval()
        with torch.no_grad():
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = outputs.last_hidden_state[:, 0, :]
            logits = self.sentiment_head(pooled)
            probs = F.softmax(logits, dim=-1)
            predicted = torch.argmax(probs, dim=-1)
            confidence = probs.gather(1, predicted.unsqueeze(1)).squeeze(1)

        return {
            "predicted_class": predicted,
            "probabilities": probs,
            "confidence": confidence,
        }

    def predict_emotion(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict emotion only (for inference).

        Returns:
            Dict with predicted class, probabilities, and confidence.
        """
        self.eval()
        with torch.no_grad():
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = outputs.last_hidden_state[:, 0, :]
            logits = self.emotion_head(pooled)
            probs = F.softmax(logits, dim=-1)
            predicted = torch.argmax(probs, dim=-1)
            confidence = probs.gather(1, predicted.unsqueeze(1)).squeeze(1)

        return {
            "predicted_class": predicted,
            "probabilities": probs,
            "confidence": confidence,
        }

    def count_parameters(self) -> dict[str, int]:
        """Count trainable and total parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        encoder = sum(p.numel() for p in self.encoder.parameters())
        heads = total - encoder

        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
            "encoder": encoder,
            "heads": heads,
        }

    def save(self, path: str | Path) -> None:
        """Save model state dict and config."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        torch.save(self.state_dict(), path / "model.pt")

        import json
        config_dict = {
            "encoder_name": self.config.encoder_name,
            "encoder_hidden_size": self.config.encoder_hidden_size,
            "sentiment_hidden_size": self.config.sentiment_hidden_size,
            "sentiment_num_classes": self.config.sentiment_num_classes,
            "sentiment_dropout": self.config.sentiment_dropout,
            "emotion_hidden_size": self.config.emotion_hidden_size,
            "emotion_num_classes": self.config.emotion_num_classes,
            "emotion_dropout": self.config.emotion_dropout,
            "sentiment_loss_weight": self.config.sentiment_loss_weight,
            "emotion_loss_weight": self.config.emotion_loss_weight,
        }
        with open(path / "config.json", "w") as f:
            json.dump(config_dict, f, indent=2)

        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str | Path) -> MultiTaskSentimentModel:
        """Load model from saved state dict and config."""
        import json

        path = Path(path)
        with open(path / "config.json") as f:
            config_dict = json.load(f)

        config = MultiTaskConfig(**config_dict)
        model = cls(config)
        model.load_state_dict(torch.load(path / "model.pt", weights_only=True))
        logger.info(f"Model loaded from {path}")
        return model
