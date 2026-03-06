"""Custom multi-task trainer with gradual unfreezing and discriminative LR.

Extends the training loop to support:
- Multi-task loss (sentiment + emotion with masking)
- Gradual unfreezing: freeze encoder for N epochs, then unfreeze
- Discriminative learning rates (lower for encoder, higher for heads)
- Class-weighted loss for imbalanced datasets
- Early stopping on validation metric
- MLflow logging integration
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


# ── Training Configuration ─────────────────────────────────────────────────


@dataclass
class TrainingConfig:
    """Full training configuration."""

    # Batch
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    per_device_eval_batch_size: int = 16

    # Epochs
    num_train_epochs: int = 10
    early_stopping_patience: int = 3
    early_stopping_metric: str = "eval_sentiment_f1_weighted"

    # Learning rates (discriminative)
    encoder_learning_rate: float = 2e-5
    head_learning_rate: float = 5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1

    # Gradual unfreezing
    freeze_encoder_epochs: int = 2

    # Loss weighting
    sentiment_loss_weight: float = 0.7
    emotion_loss_weight: float = 0.3

    # Precision
    fp16: bool = True
    max_seq_length: int = 128

    # Checkpointing
    save_steps: int = 500
    save_total_limit: int = 3
    eval_steps: int = 500
    logging_steps: int = 100

    # Reproducibility
    seed: int = 42

    # Output
    output_dir: str = "checkpoints"

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingConfig:
        """Load from training YAML config."""
        import yaml

        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        t = raw.get("training", {})
        return cls(
            per_device_train_batch_size=int(t.get("per_device_train_batch_size", 8)),
            gradient_accumulation_steps=int(t.get("gradient_accumulation_steps", 4)),
            per_device_eval_batch_size=int(t.get("per_device_eval_batch_size", 16)),
            num_train_epochs=int(t.get("num_train_epochs", 10)),
            early_stopping_patience=int(t.get("early_stopping_patience", 3)),
            early_stopping_metric=str(t.get("early_stopping_metric", "eval_sentiment_f1_weighted")),
            encoder_learning_rate=float(t.get("encoder_learning_rate", 2e-5)),
            head_learning_rate=float(t.get("head_learning_rate", 5e-4)),
            weight_decay=float(t.get("weight_decay", 0.01)),
            warmup_ratio=float(t.get("warmup_ratio", 0.1)),
            freeze_encoder_epochs=int(t.get("freeze_encoder_epochs", 2)),
            sentiment_loss_weight=float(t.get("sentiment_loss_weight", 0.7)),
            emotion_loss_weight=float(t.get("emotion_loss_weight", 0.3)),
            fp16=bool(t.get("fp16", True)),
            max_seq_length=int(t.get("max_seq_length", 128)),
            save_steps=int(t.get("save_steps", 500)),
            save_total_limit=int(t.get("save_total_limit", 3)),
            eval_steps=int(t.get("eval_steps", 500)),
            logging_steps=int(t.get("logging_steps", 100)),
            seed=int(t.get("seed", 42)),
            output_dir=str(t.get("checkpoint_dir", "checkpoints")),
        )


# ── Training State ─────────────────────────────────────────────────────────


@dataclass
class TrainingState:
    """Tracks training progress and best metrics."""

    epoch: int = 0
    global_step: int = 0
    best_metric: float = 0.0
    best_epoch: int = 0
    patience_counter: int = 0
    is_encoder_frozen: bool = True
    training_history: list[dict] = field(default_factory=list)


@dataclass
class EpochMetrics:
    """Metrics from a single training/evaluation epoch."""

    epoch: int
    phase: str  # "train" or "eval"
    loss: float = 0.0
    sentiment_loss: float = 0.0
    emotion_loss: float = 0.0
    sentiment_accuracy: float = 0.0
    emotion_accuracy: float = 0.0
    sentiment_f1_weighted: float = 0.0
    emotion_f1_weighted: float = 0.0
    learning_rate: float = 0.0
    duration_seconds: float = 0.0
    samples_per_second: float = 0.0


# ── Multi-Task Trainer ─────────────────────────────────────────────────────


class MultiTaskTrainer:
    """Custom trainer for multi-task sentiment + emotion model.

    Handles the full training loop including:
    - Gradual encoder unfreezing after N epochs
    - Discriminative learning rates
    - Multi-task loss with label masking
    - Periodic evaluation and checkpointing
    - Early stopping
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        train_dataloader: DataLoader,
        eval_dataloader: DataLoader | None = None,
        sentiment_class_weights: torch.Tensor | None = None,
        emotion_class_weights: torch.Tensor | None = None,
        device: str | None = None,
    ):
        self.model = model
        self.config = config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Move model to device
        self.model.to(self.device)

        # Class weights for imbalanced loss
        self.sentiment_weights = sentiment_class_weights
        self.emotion_weights = emotion_class_weights
        if self.sentiment_weights is not None:
            self.sentiment_weights = self.sentiment_weights.to(self.device)
        if self.emotion_weights is not None:
            self.emotion_weights = self.emotion_weights.to(self.device)

        # Training state
        self.state = TrainingState()

        # Optimizer (set up lazily or in train())
        self.optimizer = None
        self.scheduler = None
        self.scaler = None

    def _setup_optimizer(self) -> None:
        """Set up optimizer with discriminative learning rates."""
        param_groups = self.model.get_parameter_groups(
            encoder_lr=self.config.encoder_learning_rate,
            head_lr=self.config.head_learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.optimizer = AdamW(param_groups)

    def _setup_scheduler(self, num_training_steps: int) -> None:
        """Set up learning rate scheduler."""
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=[
                self.config.encoder_learning_rate,
                self.config.encoder_learning_rate,
                self.config.head_learning_rate,
                self.config.head_learning_rate,
            ],
            total_steps=num_training_steps,
            pct_start=self.config.warmup_ratio,
            anneal_strategy="cos",
        )

    def _compute_loss(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute multi-task loss with label masking and class weights.

        Args:
            outputs: Model forward pass outputs.
            batch: Input batch with labels and masks.

        Returns:
            Weighted multi-task loss tensor.
        """
        total_loss = torch.tensor(0.0, device=self.device)

        # Sentiment loss
        if "sentiment_labels" in batch:
            mask = batch.get("sentiment_mask", batch["sentiment_labels"] != -1)
            if mask.any():
                logits = outputs["sentiment_logits"][mask]
                labels = batch["sentiment_labels"][mask]
                loss_fn = nn.CrossEntropyLoss(weight=self.sentiment_weights)
                s_loss = loss_fn(logits, labels)
                total_loss = total_loss + self.config.sentiment_loss_weight * s_loss

        # Emotion loss
        if "emotion_labels" in batch:
            mask = batch.get("emotion_mask", batch["emotion_labels"] != -1)
            if mask.any():
                logits = outputs["emotion_logits"][mask]
                labels = batch["emotion_labels"][mask]
                loss_fn = nn.CrossEntropyLoss(weight=self.emotion_weights)
                e_loss = loss_fn(logits, labels)
                total_loss = total_loss + self.config.emotion_loss_weight * e_loss

        return total_loss

    def train_epoch(self, epoch: int) -> EpochMetrics:
        """Run a single training epoch.

        Args:
            epoch: Current epoch number (0-indexed).

        Returns:
            EpochMetrics with training losses and throughput.
        """
        self.model.train()
        total_loss = 0.0
        total_sentiment_loss = 0.0
        total_emotion_loss = 0.0
        num_steps = 0
        start_time = time.time()

        self.optimizer.zero_grad()

        for step, batch in enumerate(self.train_dataloader):
            # Move batch to device
            batch = {k: v.to(self.device) for k, v in batch.items()}

            # Forward pass
            if self.config.fp16 and self.scaler is not None:
                with torch.amp.autocast("cuda"):
                    outputs = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        sentiment_labels=batch.get("sentiment_labels"),
                        emotion_labels=batch.get("emotion_labels"),
                        sentiment_mask=batch.get("sentiment_mask"),
                        emotion_mask=batch.get("emotion_mask"),
                    )
                    loss = self._compute_loss(outputs, batch)
                    loss = loss / self.config.gradient_accumulation_steps

                self.scaler.scale(loss).backward()
            else:
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    sentiment_labels=batch.get("sentiment_labels"),
                    emotion_labels=batch.get("emotion_labels"),
                    sentiment_mask=batch.get("sentiment_mask"),
                    emotion_mask=batch.get("emotion_mask"),
                )
                loss = self._compute_loss(outputs, batch)
                loss = loss / self.config.gradient_accumulation_steps
                loss.backward()

            total_loss += loss.item() * self.config.gradient_accumulation_steps

            if "sentiment_loss" in outputs:
                total_sentiment_loss += outputs["sentiment_loss"].item()
            if "emotion_loss" in outputs:
                total_emotion_loss += outputs["emotion_loss"].item()

            # Gradient accumulation step
            if (step + 1) % self.config.gradient_accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                if self.scheduler is not None:
                    self.scheduler.step()

                self.optimizer.zero_grad()
                self.state.global_step += 1
                num_steps += 1

        duration = time.time() - start_time
        n_samples = len(self.train_dataloader.dataset)

        return EpochMetrics(
            epoch=epoch,
            phase="train",
            loss=total_loss / max(num_steps, 1),
            sentiment_loss=total_sentiment_loss / max(num_steps, 1),
            emotion_loss=total_emotion_loss / max(num_steps, 1),
            learning_rate=self.optimizer.param_groups[0]["lr"],
            duration_seconds=round(duration, 1),
            samples_per_second=round(n_samples / duration, 1) if duration > 0 else 0,
        )

    @torch.no_grad()
    def evaluate(self, epoch: int) -> EpochMetrics:
        """Run evaluation on the validation set.

        Computes loss, accuracy, and F1 scores for both tasks.

        Args:
            epoch: Current epoch number.

        Returns:
            EpochMetrics with evaluation metrics.
        """
        if self.eval_dataloader is None:
            return EpochMetrics(epoch=epoch, phase="eval")

        self.model.eval()
        total_loss = 0.0
        num_steps = 0
        start_time = time.time()

        all_sentiment_preds = []
        all_sentiment_labels = []
        all_emotion_preds = []
        all_emotion_labels = []

        for batch in self.eval_dataloader:
            batch = {k: v.to(self.device) for k, v in batch.items()}

            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                sentiment_labels=batch.get("sentiment_labels"),
                emotion_labels=batch.get("emotion_labels"),
                sentiment_mask=batch.get("sentiment_mask"),
                emotion_mask=batch.get("emotion_mask"),
            )

            loss = self._compute_loss(outputs, batch)
            total_loss += loss.item()
            num_steps += 1

            # Collect predictions
            if "sentiment_labels" in batch:
                mask = batch.get("sentiment_mask", batch["sentiment_labels"] != -1)
                if mask.any():
                    preds = outputs["sentiment_logits"][mask].argmax(dim=-1)
                    all_sentiment_preds.extend(preds.cpu().tolist())
                    all_sentiment_labels.extend(batch["sentiment_labels"][mask].cpu().tolist())

            if "emotion_labels" in batch:
                mask = batch.get("emotion_mask", batch["emotion_labels"] != -1)
                if mask.any():
                    preds = outputs["emotion_logits"][mask].argmax(dim=-1)
                    all_emotion_preds.extend(preds.cpu().tolist())
                    all_emotion_labels.extend(batch["emotion_labels"][mask].cpu().tolist())

        duration = time.time() - start_time

        # Compute metrics
        metrics = EpochMetrics(
            epoch=epoch,
            phase="eval",
            loss=total_loss / max(num_steps, 1),
            duration_seconds=round(duration, 1),
        )

        if all_sentiment_preds:
            metrics.sentiment_accuracy = _accuracy(all_sentiment_labels, all_sentiment_preds)
            metrics.sentiment_f1_weighted = _f1_weighted(all_sentiment_labels, all_sentiment_preds)

        if all_emotion_preds:
            metrics.emotion_accuracy = _accuracy(all_emotion_labels, all_emotion_preds)
            metrics.emotion_f1_weighted = _f1_weighted(all_emotion_labels, all_emotion_preds)

        return metrics

    def train(self) -> TrainingState:
        """Run the full training loop.

        Returns:
            Final TrainingState with history.
        """
        logger.info(f"Starting training for {self.config.num_train_epochs} epochs")
        logger.info(f"Device: {self.device}")
        logger.info(f"Train batches: {len(self.train_dataloader)}")

        # Setup
        self._setup_optimizer()
        total_steps = (
            len(self.train_dataloader)
            // self.config.gradient_accumulation_steps
            * self.config.num_train_epochs
        )
        self._setup_scheduler(total_steps)

        if self.config.fp16 and self.device == "cuda":
            self.scaler = torch.amp.GradScaler("cuda")

        # Freeze encoder initially
        if self.config.freeze_encoder_epochs > 0:
            self.model.freeze_encoder()
            self.state.is_encoder_frozen = True
            logger.info(
                f"Encoder frozen for first {self.config.freeze_encoder_epochs} epochs"
            )

        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(self.config.num_train_epochs):
            self.state.epoch = epoch

            # Gradual unfreezing
            if (
                self.state.is_encoder_frozen
                and epoch >= self.config.freeze_encoder_epochs
            ):
                self.model.unfreeze_encoder()
                self.state.is_encoder_frozen = False
                # Re-setup optimizer to include encoder params
                self._setup_optimizer()
                remaining_steps = (
                    len(self.train_dataloader)
                    // self.config.gradient_accumulation_steps
                    * (self.config.num_train_epochs - epoch)
                )
                self._setup_scheduler(remaining_steps)
                logger.info(f"Epoch {epoch}: Encoder unfrozen")

            # Train
            train_metrics = self.train_epoch(epoch)
            logger.info(
                f"Epoch {epoch} [train] loss={train_metrics.loss:.4f} "
                f"lr={train_metrics.learning_rate:.2e} "
                f"({train_metrics.samples_per_second:.0f} samples/s)"
            )

            # Evaluate
            eval_metrics = self.evaluate(epoch)
            logger.info(
                f"Epoch {epoch} [eval] loss={eval_metrics.loss:.4f} "
                f"sent_f1={eval_metrics.sentiment_f1_weighted:.4f} "
                f"emo_f1={eval_metrics.emotion_f1_weighted:.4f}"
            )

            # Record history
            self.state.training_history.append({
                "epoch": epoch,
                "train": _metrics_to_dict(train_metrics),
                "eval": _metrics_to_dict(eval_metrics),
            })

            # Early stopping check
            current_metric = getattr(
                eval_metrics,
                self.config.early_stopping_metric.replace("eval_", ""),
                eval_metrics.sentiment_f1_weighted,
            )

            if current_metric > self.state.best_metric:
                self.state.best_metric = current_metric
                self.state.best_epoch = epoch
                self.state.patience_counter = 0

                # Save best model
                self.model.save(output_dir / "best")
                logger.info(
                    f"New best: {self.config.early_stopping_metric}="
                    f"{current_metric:.4f} at epoch {epoch}"
                )
            else:
                self.state.patience_counter += 1
                if self.state.patience_counter >= self.config.early_stopping_patience:
                    logger.info(
                        f"Early stopping at epoch {epoch} "
                        f"(patience={self.config.early_stopping_patience})"
                    )
                    break

        # Save training history
        history_path = output_dir / "training_history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(self.state.training_history, f, indent=2)

        logger.info(
            f"Training complete. Best {self.config.early_stopping_metric}="
            f"{self.state.best_metric:.4f} at epoch {self.state.best_epoch}"
        )

        return self.state


# ── Metric Helpers ─────────────────────────────────────────────────────────


def _accuracy(labels: list[int], preds: list[int]) -> float:
    """Compute accuracy."""
    if not labels:
        return 0.0
    correct = sum(1 for l, p in zip(labels, preds) if l == p)
    return round(correct / len(labels), 4)


def _f1_weighted(labels: list[int], preds: list[int]) -> float:
    """Compute weighted F1 score."""
    if not labels:
        return 0.0
    try:
        from sklearn.metrics import f1_score
        return round(float(f1_score(labels, preds, average="weighted", zero_division=0)), 4)
    except ImportError:
        # Fallback to accuracy if sklearn not available
        return _accuracy(labels, preds)


def _metrics_to_dict(m: EpochMetrics) -> dict:
    """Convert EpochMetrics to dict for JSON serialization."""
    return {
        "loss": m.loss,
        "sentiment_loss": m.sentiment_loss,
        "emotion_loss": m.emotion_loss,
        "sentiment_accuracy": m.sentiment_accuracy,
        "emotion_accuracy": m.emotion_accuracy,
        "sentiment_f1_weighted": m.sentiment_f1_weighted,
        "emotion_f1_weighted": m.emotion_f1_weighted,
        "learning_rate": m.learning_rate,
        "duration_seconds": m.duration_seconds,
        "samples_per_second": m.samples_per_second,
    }
