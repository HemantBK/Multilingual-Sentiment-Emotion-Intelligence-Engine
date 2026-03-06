"""Optuna hyperparameter search for model training.

Defines the search space, objective function, and study management
for the multi-task sentiment/emotion model. Uses TPE sampler with
median pruning for efficient search.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


# ── Search Space Configuration ─────────────────────────────────────────────


@dataclass
class SearchSpace:
    """Defines the hyperparameter search space."""

    # Learning rates
    encoder_lr_range: tuple[float, float] = (1e-5, 5e-5)
    head_lr_range: tuple[float, float] = (1e-4, 1e-3)

    # Batch size
    batch_sizes: list[int] = field(default_factory=lambda: [8, 16])
    gradient_accumulation: list[int] = field(default_factory=lambda: [2, 4])

    # Regularization
    dropout_range: tuple[float, float] = (0.1, 0.5)
    weight_decay_range: tuple[float, float] = (0.0, 0.1)

    # Warmup
    warmup_ratio_range: tuple[float, float] = (0.0, 0.2)

    # Multi-task
    sentiment_loss_weight_range: tuple[float, float] = (0.5, 0.9)

    # Architecture
    head_hidden_sizes: list[int] = field(default_factory=lambda: [128, 256, 512])

    # Training
    freeze_encoder_epochs: list[int] = field(default_factory=lambda: [0, 1, 2, 3])
    max_epochs: int = 10


def suggest_hparams(trial, search_space: SearchSpace | None = None) -> dict:
    """Suggest hyperparameters from the search space using an Optuna trial.

    Args:
        trial: Optuna trial object.
        search_space: Search space configuration.

    Returns:
        Dict of suggested hyperparameters.
    """
    if search_space is None:
        search_space = SearchSpace()

    return {
        # Learning rates
        "encoder_lr": trial.suggest_float(
            "encoder_lr", *search_space.encoder_lr_range, log=True
        ),
        "head_lr": trial.suggest_float(
            "head_lr", *search_space.head_lr_range, log=True
        ),

        # Batch settings
        "batch_size": trial.suggest_categorical(
            "batch_size", search_space.batch_sizes
        ),
        "gradient_accumulation": trial.suggest_categorical(
            "gradient_accumulation", search_space.gradient_accumulation
        ),

        # Regularization
        "dropout": trial.suggest_float(
            "dropout", *search_space.dropout_range
        ),
        "weight_decay": trial.suggest_float(
            "weight_decay", *search_space.weight_decay_range
        ),

        # Warmup
        "warmup_ratio": trial.suggest_float(
            "warmup_ratio", *search_space.warmup_ratio_range
        ),

        # Multi-task
        "sentiment_loss_weight": trial.suggest_float(
            "sentiment_loss_weight", *search_space.sentiment_loss_weight_range
        ),

        # Architecture
        "head_hidden_size": trial.suggest_categorical(
            "head_hidden_size", search_space.head_hidden_sizes
        ),

        # Training strategy
        "freeze_encoder_epochs": trial.suggest_categorical(
            "freeze_encoder_epochs", search_space.freeze_encoder_epochs
        ),
    }


# ── Study Management ───────────────────────────────────────────────────────


@dataclass
class SearchResult:
    """Result from a hyperparameter search."""

    best_params: dict
    best_value: float
    n_trials: int
    study_name: str
    all_trials: list[dict] = field(default_factory=list)


def create_study(
    study_name: str = "multitask-hparam-search",
    direction: str = "maximize",
    n_startup_trials: int = 5,
    storage: str | None = None,
) -> "optuna.Study":
    """Create an Optuna study with TPE sampler and median pruner.

    Args:
        study_name: Name of the study.
        direction: "maximize" for F1, "minimize" for loss.
        n_startup_trials: Random trials before TPE kicks in.
        storage: Optional SQLite storage path.

    Returns:
        Optuna Study object.
    """
    import optuna

    sampler = optuna.samplers.TPESampler(
        n_startup_trials=n_startup_trials,
        seed=42,
    )

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=3,
        n_warmup_steps=2,
    )

    study = optuna.create_study(
        study_name=study_name,
        direction=direction,
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        load_if_exists=True,
    )

    return study


def run_search(
    objective_fn,
    n_trials: int = 20,
    study_name: str = "multitask-hparam-search",
    direction: str = "maximize",
    timeout: int | None = None,
    storage: str | None = None,
) -> SearchResult:
    """Run the hyperparameter search.

    Args:
        objective_fn: Callable that takes a trial and returns a metric value.
        n_trials: Number of trials to run.
        study_name: Name for the study.
        direction: "maximize" or "minimize".
        timeout: Optional timeout in seconds.
        storage: Optional storage path.

    Returns:
        SearchResult with best params and trial history.
    """
    study = create_study(study_name, direction, storage=storage)

    study.optimize(
        objective_fn,
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True,
    )

    all_trials = []
    for trial in study.trials:
        all_trials.append({
            "number": trial.number,
            "value": trial.value,
            "params": trial.params,
            "state": str(trial.state),
        })

    result = SearchResult(
        best_params=study.best_params,
        best_value=study.best_value,
        n_trials=len(study.trials),
        study_name=study_name,
        all_trials=all_trials,
    )

    logger.info(
        f"Search complete. Best value: {result.best_value:.4f}, "
        f"Best params: {result.best_params}"
    )

    return result


def save_search_results(
    result: SearchResult,
    output_path: str | Path,
) -> None:
    """Save search results to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "study_name": result.study_name,
        "best_value": result.best_value,
        "best_params": result.best_params,
        "n_trials": result.n_trials,
        "all_trials": result.all_trials,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)

    logger.info(f"Search results saved to {output_path}")


def load_search_results(path: str | Path) -> SearchResult:
    """Load search results from JSON."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    return SearchResult(
        best_params=data["best_params"],
        best_value=data["best_value"],
        n_trials=data["n_trials"],
        study_name=data["study_name"],
        all_trials=data.get("all_trials", []),
    )
