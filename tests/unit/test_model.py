"""Tests for multi-task model architecture and inference."""

import pytest
import numpy as np

torch = pytest.importorskip("torch", reason="torch not installed")

import torch.nn as nn

from src.models.model import (
    ClassificationHead,
    MultiTaskConfig,
    MultiTaskSentimentModel,
)
from src.models.inference import (
    PredictionResult,
    SENTIMENT_LABELS,
    EMOTION_LABELS,
)
from src.models.hparam_search import (
    SearchResult,
    SearchSpace,
    save_search_results,
    load_search_results,
)


# ── Fixtures ────────────────────────────────────────────────────────────────


class _TinyEncoder(nn.Module):
    """Minimal mock encoder for testing without HF downloads."""

    def __init__(self, hidden_size: int = 32, vocab_size: int = 1000):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, input_ids, attention_mask=None, **kwargs):
        embeddings = self.embeddings(input_ids)

        class _Output:
            def __init__(self, hidden_states):
                self.last_hidden_state = hidden_states

        return _Output(embeddings)


@pytest.fixture
def config():
    """Small model config for fast tests."""
    return MultiTaskConfig(
        encoder_name="mock",  # Won't be used for from_pretrained
        encoder_hidden_size=32,
        sentiment_hidden_size=16,
        sentiment_num_classes=3,
        sentiment_dropout=0.1,
        emotion_hidden_size=16,
        emotion_num_classes=6,
        emotion_dropout=0.1,
    )


@pytest.fixture
def model(config):
    """Create a tiny model with mock encoder for testing."""
    model = MultiTaskSentimentModel.__new__(MultiTaskSentimentModel)
    nn.Module.__init__(model)
    model.config = config
    model.encoder = _TinyEncoder(hidden_size=config.encoder_hidden_size)
    model.sentiment_head = ClassificationHead(
        input_size=config.encoder_hidden_size,
        hidden_size=config.sentiment_hidden_size,
        num_classes=config.sentiment_num_classes,
        dropout=config.sentiment_dropout,
    )
    model.emotion_head = ClassificationHead(
        input_size=config.encoder_hidden_size,
        hidden_size=config.emotion_hidden_size,
        num_classes=config.emotion_num_classes,
        dropout=config.emotion_dropout,
    )
    model.sentiment_loss_weight = config.sentiment_loss_weight
    model.emotion_loss_weight = config.emotion_loss_weight
    return model


@pytest.fixture
def dummy_batch():
    """Dummy input batch for forward pass tests."""
    batch_size = 4
    seq_len = 16
    return {
        "input_ids": torch.randint(0, 1000, (batch_size, seq_len)),
        "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
        "sentiment_labels": torch.tensor([0, 1, 2, 0]),
        "emotion_labels": torch.tensor([3, -1, 1, 5]),
    }


# ── ClassificationHead Tests ──────────────────────────────────────────────


class TestClassificationHead:
    def test_output_shape(self):
        head = ClassificationHead(input_size=32, hidden_size=16, num_classes=3)
        x = torch.randn(4, 32)
        out = head(x)
        assert out.shape == (4, 3)

    def test_different_num_classes(self):
        head = ClassificationHead(input_size=32, hidden_size=16, num_classes=6)
        x = torch.randn(2, 32)
        out = head(x)
        assert out.shape == (2, 6)

    def test_single_sample(self):
        head = ClassificationHead(input_size=64, hidden_size=32, num_classes=3)
        x = torch.randn(1, 64)
        out = head(x)
        assert out.shape == (1, 3)


# ── MultiTaskConfig Tests ─────────────────────────────────────────────────


class TestMultiTaskConfig:
    def test_default_values(self):
        config = MultiTaskConfig()
        assert config.encoder_name == "FacebookAI/xlm-roberta-base"
        assert config.sentiment_num_classes == 3
        assert config.emotion_num_classes == 6
        assert config.sentiment_loss_weight == 0.7
        assert config.emotion_loss_weight == 0.3

    def test_from_yaml(self):
        from src.config.settings import PROJECT_ROOT
        yaml_path = PROJECT_ROOT / "configs" / "training" / "xlm_roberta_multitask.yaml"
        if yaml_path.exists():
            config = MultiTaskConfig.from_yaml(yaml_path)
            assert config.sentiment_loss_weight == 0.7
            assert config.emotion_loss_weight == 0.3
            assert config.sentiment_num_classes == 3


# ── MultiTaskSentimentModel Tests ─────────────────────────────────────────


class TestMultiTaskSentimentModel:
    def test_forward_without_labels(self, model, dummy_batch):
        outputs = model(
            input_ids=dummy_batch["input_ids"],
            attention_mask=dummy_batch["attention_mask"],
        )
        assert "sentiment_logits" in outputs
        assert "emotion_logits" in outputs
        assert outputs["sentiment_logits"].shape == (4, 3)
        assert outputs["emotion_logits"].shape == (4, 6)
        assert "loss" not in outputs  # No labels provided

    def test_forward_with_sentiment_labels(self, model, dummy_batch):
        outputs = model(
            input_ids=dummy_batch["input_ids"],
            attention_mask=dummy_batch["attention_mask"],
            sentiment_labels=dummy_batch["sentiment_labels"],
        )
        assert "loss" in outputs
        assert "sentiment_loss" in outputs
        assert outputs["loss"].ndim == 0  # Scalar loss

    def test_forward_with_both_labels(self, model, dummy_batch):
        outputs = model(
            input_ids=dummy_batch["input_ids"],
            attention_mask=dummy_batch["attention_mask"],
            sentiment_labels=dummy_batch["sentiment_labels"],
            emotion_labels=dummy_batch["emotion_labels"],
        )
        assert "loss" in outputs
        assert "sentiment_loss" in outputs
        # emotion_labels has -1 entries, so emotion_loss should exist for valid ones
        assert "emotion_loss" in outputs

    def test_masked_labels_excluded(self, model, dummy_batch):
        # All sentiment labels are -1 -> no sentiment loss
        all_masked = torch.full((4,), -1, dtype=torch.long)
        outputs = model(
            input_ids=dummy_batch["input_ids"],
            attention_mask=dummy_batch["attention_mask"],
            sentiment_labels=all_masked,
        )
        assert "sentiment_loss" not in outputs

    def test_freeze_unfreeze(self, model):
        model.freeze_encoder()
        params = model.count_parameters()
        assert params["frozen"] > 0
        assert params["trainable"] < params["total"]

        model.unfreeze_encoder()
        params = model.count_parameters()
        assert params["frozen"] == 0
        assert params["trainable"] == params["total"]

    def test_parameter_groups(self, model):
        groups = model.get_parameter_groups(encoder_lr=2e-5, head_lr=5e-4)
        assert len(groups) == 4
        assert groups[0]["lr"] == 2e-5  # Encoder with decay
        assert groups[2]["lr"] == 5e-4  # Heads with decay

    def test_count_parameters(self, model):
        params = model.count_parameters()
        assert params["total"] > 0
        assert params["encoder"] > 0
        assert params["heads"] > 0
        assert params["total"] == params["encoder"] + params["heads"]

    def test_predict_sentiment(self, model, dummy_batch):
        result = model.predict_sentiment(
            dummy_batch["input_ids"],
            dummy_batch["attention_mask"],
        )
        assert "predicted_class" in result
        assert "probabilities" in result
        assert "confidence" in result
        assert result["predicted_class"].shape == (4,)
        assert result["probabilities"].shape == (4, 3)
        # Probabilities should sum to 1
        prob_sums = result["probabilities"].sum(dim=-1)
        assert torch.allclose(prob_sums, torch.ones(4), atol=1e-5)

    def test_predict_emotion(self, model, dummy_batch):
        result = model.predict_emotion(
            dummy_batch["input_ids"],
            dummy_batch["attention_mask"],
        )
        assert result["predicted_class"].shape == (4,)
        assert result["probabilities"].shape == (4, 6)

    def test_save_state_dict(self, model, tmp_path):
        """Test saving model state dict (load requires AutoModel, tested in integration)."""
        save_path = tmp_path / "test_model"
        model.save(save_path)
        assert (save_path / "model.pt").exists()
        assert (save_path / "config.json").exists()

        # Verify config was saved correctly
        import json
        with open(save_path / "config.json") as f:
            saved_config = json.load(f)
        assert saved_config["encoder_hidden_size"] == 32
        assert saved_config["sentiment_num_classes"] == 3


# ── PredictionResult Tests ────────────────────────────────────────────────


class TestPredictionResult:
    def test_basic_creation(self):
        result = PredictionResult(
            text="hello",
            language="en",
            language_confidence=0.99,
            is_code_switched=False,
            sentiment_label="positive",
            sentiment_confidence=0.85,
        )
        assert result.sentiment_label == "positive"
        assert result.language == "en"

    def test_with_emotion(self):
        result = PredictionResult(
            text="I'm so happy!",
            language="en",
            language_confidence=0.99,
            is_code_switched=False,
            sentiment_label="positive",
            sentiment_confidence=0.9,
            emotion_label="joy",
            emotion_confidence=0.85,
        )
        assert result.emotion_label == "joy"


# ── Label Maps ────────────────────────────────────────────────────────────


class TestLabelMaps:
    def test_sentiment_labels(self):
        assert SENTIMENT_LABELS[0] == "negative"
        assert SENTIMENT_LABELS[1] == "neutral"
        assert SENTIMENT_LABELS[2] == "positive"
        assert len(SENTIMENT_LABELS) == 3

    def test_emotion_labels(self):
        assert EMOTION_LABELS[0] == "anger"
        assert EMOTION_LABELS[3] == "joy"
        assert len(EMOTION_LABELS) == 6


# ── Hyperparameter Search Tests ───────────────────────────────────────────


class TestSearchSpace:
    def test_default_values(self):
        space = SearchSpace()
        assert space.encoder_lr_range == (1e-5, 5e-5)
        assert 8 in space.batch_sizes
        assert 256 in space.head_hidden_sizes

    def test_suggest_hparams(self):
        import optuna

        from src.models.hparam_search import suggest_hparams

        study = optuna.create_study(direction="maximize")

        def objective(trial):
            params = suggest_hparams(trial)
            assert "encoder_lr" in params
            assert "head_lr" in params
            assert "batch_size" in params
            assert "dropout" in params
            assert "sentiment_loss_weight" in params
            return 0.5

        study.optimize(objective, n_trials=1)


class TestSearchResults:
    def test_save_and_load(self, tmp_path):
        result = SearchResult(
            best_params={"lr": 0.001, "dropout": 0.3},
            best_value=0.85,
            n_trials=10,
            study_name="test",
        )
        path = tmp_path / "results.json"
        save_search_results(result, path)

        loaded = load_search_results(path)
        assert loaded.best_value == 0.85
        assert loaded.best_params["lr"] == 0.001
        assert loaded.n_trials == 10
