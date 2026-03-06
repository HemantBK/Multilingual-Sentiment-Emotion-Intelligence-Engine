"""Tests for multi-task trainer."""

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.model import ClassificationHead, MultiTaskConfig
from src.models.trainer import (
    EpochMetrics,
    MultiTaskTrainer,
    TrainingConfig,
    TrainingState,
    _accuracy,
    _f1_weighted,
    _metrics_to_dict,
)


# ── Fixtures ────────────────────────────────────────────────────────────────


class _TinyEncoder(nn.Module):
    """Minimal mock encoder for testing without HF downloads."""

    def __init__(self, hidden_size: int = 32, vocab_size: int = 100):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, input_ids, attention_mask=None, **kwargs):
        embeddings = self.embeddings(input_ids)

        class _Output:
            def __init__(self, hidden_states):
                self.last_hidden_state = hidden_states

        return _Output(embeddings)


def _make_model(hidden_size=32):
    """Create a tiny model with mock encoder."""
    from src.models.model import MultiTaskSentimentModel

    config = MultiTaskConfig(
        encoder_name="mock",
        encoder_hidden_size=hidden_size,
        sentiment_hidden_size=16,
        sentiment_num_classes=3,
        sentiment_dropout=0.0,
        emotion_hidden_size=16,
        emotion_num_classes=6,
        emotion_dropout=0.0,
    )

    model = MultiTaskSentimentModel.__new__(MultiTaskSentimentModel)
    nn.Module.__init__(model)
    model.config = config
    model.encoder = _TinyEncoder(hidden_size=hidden_size)
    model.sentiment_head = ClassificationHead(
        input_size=hidden_size, hidden_size=16, num_classes=3, dropout=0.0,
    )
    model.emotion_head = ClassificationHead(
        input_size=hidden_size, hidden_size=16, num_classes=6, dropout=0.0,
    )
    model.sentiment_loss_weight = config.sentiment_loss_weight
    model.emotion_loss_weight = config.emotion_loss_weight
    return model


class _SimpleDataset(torch.utils.data.Dataset):
    """Tiny dataset for trainer tests."""

    def __init__(self, n=16, seq_len=8):
        self.n = n
        self.seq_len = seq_len

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {
            "input_ids": torch.randint(0, 100, (self.seq_len,)),
            "attention_mask": torch.ones(self.seq_len, dtype=torch.long),
            "sentiment_labels": torch.tensor(idx % 3, dtype=torch.long),
            "emotion_labels": torch.tensor(idx % 6, dtype=torch.long),
            "sentiment_mask": torch.tensor(True),
            "emotion_mask": torch.tensor(True),
        }


def _collate(batch):
    return {
        k: torch.stack([b[k] for b in batch])
        for k in batch[0]
    }


@pytest.fixture
def tiny_trainer():
    model = _make_model()
    train_ds = _SimpleDataset(n=16)
    eval_ds = _SimpleDataset(n=8)
    config = TrainingConfig(
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        per_device_eval_batch_size=4,
        num_train_epochs=2,
        early_stopping_patience=5,
        freeze_encoder_epochs=1,
        fp16=False,
        encoder_learning_rate=1e-3,
        head_learning_rate=1e-3,
        warmup_ratio=0.0,
    )
    train_loader = DataLoader(train_ds, batch_size=4, collate_fn=_collate)
    eval_loader = DataLoader(eval_ds, batch_size=4, collate_fn=_collate)
    return MultiTaskTrainer(
        model=model,
        config=config,
        train_dataloader=train_loader,
        eval_dataloader=eval_loader,
        device="cpu",
    )


# ── TrainingConfig Tests ──────────────────────────────────────────────────


class TestTrainingConfig:
    def test_defaults(self):
        config = TrainingConfig()
        assert config.num_train_epochs == 10
        assert config.encoder_learning_rate == 2e-5
        assert config.head_learning_rate == 5e-4
        assert config.freeze_encoder_epochs == 2
        assert config.sentiment_loss_weight == 0.7

    def test_from_yaml(self, tmp_path):
        yaml_content = """
training:
  num_train_epochs: 5
  per_device_train_batch_size: 16
  encoder_learning_rate: 3e-5
  freeze_encoder_epochs: 3
"""
        yaml_file = tmp_path / "config.yaml"
        yaml_file.write_text(yaml_content)
        config = TrainingConfig.from_yaml(yaml_file)
        assert config.num_train_epochs == 5
        assert config.per_device_train_batch_size == 16
        assert config.encoder_learning_rate == 3e-5
        assert config.freeze_encoder_epochs == 3


# ── TrainingState Tests ───────────────────────────────────────────────────


class TestTrainingState:
    def test_defaults(self):
        state = TrainingState()
        assert state.epoch == 0
        assert state.global_step == 0
        assert state.best_metric == 0.0
        assert state.patience_counter == 0
        assert state.training_history == []

    def test_mutation(self):
        state = TrainingState()
        state.epoch = 5
        state.best_metric = 0.85
        assert state.epoch == 5
        assert state.best_metric == 0.85


# ── EpochMetrics Tests ────────────────────────────────────────────────────


class TestEpochMetrics:
    def test_creation(self):
        m = EpochMetrics(epoch=0, phase="train", loss=0.5)
        assert m.epoch == 0
        assert m.phase == "train"
        assert m.loss == 0.5

    def test_defaults(self):
        m = EpochMetrics(epoch=1, phase="eval")
        assert m.sentiment_accuracy == 0.0
        assert m.emotion_f1_weighted == 0.0


# ── Metric Helpers ────────────────────────────────────────────────────────


class TestMetricHelpers:
    def test_accuracy_perfect(self):
        assert _accuracy([0, 1, 2], [0, 1, 2]) == 1.0

    def test_accuracy_zero(self):
        assert _accuracy([0, 1, 2], [1, 2, 0]) == 0.0

    def test_accuracy_empty(self):
        assert _accuracy([], []) == 0.0

    def test_accuracy_partial(self):
        assert _accuracy([0, 1, 2, 0], [0, 1, 0, 0]) == 0.75

    def test_f1_weighted_perfect(self):
        f1 = _f1_weighted([0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2])
        assert f1 == 1.0

    def test_f1_weighted_empty(self):
        assert _f1_weighted([], []) == 0.0

    def test_metrics_to_dict(self):
        m = EpochMetrics(epoch=1, phase="train", loss=0.5, sentiment_accuracy=0.8)
        d = _metrics_to_dict(m)
        assert d["loss"] == 0.5
        assert d["sentiment_accuracy"] == 0.8
        assert "learning_rate" in d


# ── MultiTaskTrainer Tests ────────────────────────────────────────────────


class TestMultiTaskTrainer:
    def test_init(self, tiny_trainer):
        assert tiny_trainer.device == "cpu"
        assert tiny_trainer.optimizer is None  # Not set up yet

    def test_setup_optimizer(self, tiny_trainer):
        tiny_trainer._setup_optimizer()
        assert tiny_trainer.optimizer is not None
        # Should have 4 param groups (encoder w/ decay, encoder no decay, heads w/ decay, heads no decay)
        assert len(tiny_trainer.optimizer.param_groups) == 4

    def test_train_epoch(self, tiny_trainer):
        tiny_trainer._setup_optimizer()
        total_steps = len(tiny_trainer.train_dataloader) * 2
        tiny_trainer._setup_scheduler(total_steps)
        metrics = tiny_trainer.train_epoch(epoch=0)
        assert isinstance(metrics, EpochMetrics)
        assert metrics.phase == "train"
        assert metrics.loss > 0  # Should have non-zero loss
        assert metrics.epoch == 0

    def test_evaluate(self, tiny_trainer):
        tiny_trainer._setup_optimizer()
        metrics = tiny_trainer.evaluate(epoch=0)
        assert isinstance(metrics, EpochMetrics)
        assert metrics.phase == "eval"
        assert metrics.loss >= 0

    def test_evaluate_no_eval_loader(self):
        model = _make_model()
        config = TrainingConfig(fp16=False, num_train_epochs=1)
        train_loader = DataLoader(
            _SimpleDataset(n=8), batch_size=4, collate_fn=_collate,
        )
        trainer = MultiTaskTrainer(
            model=model, config=config,
            train_dataloader=train_loader,
            eval_dataloader=None,
            device="cpu",
        )
        metrics = trainer.evaluate(epoch=0)
        assert metrics.phase == "eval"
        assert metrics.loss == 0.0

    def test_compute_loss(self, tiny_trainer):
        tiny_trainer._setup_optimizer()
        batch = {
            "input_ids": torch.randint(0, 100, (4, 8)),
            "attention_mask": torch.ones(4, 8, dtype=torch.long),
            "sentiment_labels": torch.tensor([0, 1, 2, 0]),
            "emotion_labels": torch.tensor([1, 3, 5, 0]),
            "sentiment_mask": torch.tensor([True, True, True, True]),
            "emotion_mask": torch.tensor([True, True, True, True]),
        }
        tiny_trainer.model.eval()
        outputs = tiny_trainer.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        loss = tiny_trainer._compute_loss(outputs, batch)
        assert loss.ndim == 0  # scalar
        assert loss.item() > 0

    def test_full_train(self, tiny_trainer, tmp_path):
        tiny_trainer.config.output_dir = str(tmp_path / "checkpoints")
        tiny_trainer.config.num_train_epochs = 2
        tiny_trainer.config.freeze_encoder_epochs = 1
        state = tiny_trainer.train()
        assert isinstance(state, TrainingState)
        assert len(state.training_history) == 2
        assert state.training_history[0]["epoch"] == 0
        # Check that history was saved
        history_path = tmp_path / "checkpoints" / "training_history.json"
        assert history_path.exists()

    def test_gradual_unfreezing(self, tiny_trainer, tmp_path):
        tiny_trainer.config.output_dir = str(tmp_path / "checkpoints")
        tiny_trainer.config.freeze_encoder_epochs = 1
        tiny_trainer.config.num_train_epochs = 2

        # Initially frozen after train starts
        state = tiny_trainer.train()
        # After training, encoder should be unfrozen
        assert not tiny_trainer.state.is_encoder_frozen

    def test_class_weights(self):
        model = _make_model()
        config = TrainingConfig(
            fp16=False, num_train_epochs=1, freeze_encoder_epochs=0,
            gradient_accumulation_steps=1,
        )
        train_loader = DataLoader(
            _SimpleDataset(n=8), batch_size=4, collate_fn=_collate,
        )
        sentiment_weights = torch.tensor([1.5, 1.0, 0.8])
        trainer = MultiTaskTrainer(
            model=model, config=config,
            train_dataloader=train_loader,
            sentiment_class_weights=sentiment_weights,
            device="cpu",
        )
        assert trainer.sentiment_weights is not None
        assert trainer.sentiment_weights.shape == (3,)
