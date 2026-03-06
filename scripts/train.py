"""Training entry point for the multi-task sentiment model.

Usage:
    python scripts/train.py --config configs/training/xlm_roberta_multitask.yaml
    python scripts/train.py --epochs 5 --batch-size 16 --output-dir checkpoints/run1
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train multi-task sentiment + emotion model",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to training YAML config file",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (overrides config)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Per-device train batch size (overrides config)",
    )
    parser.add_argument(
        "--encoder-lr",
        type=float,
        default=None,
        help="Encoder learning rate (overrides config)",
    )
    parser.add_argument(
        "--head-lr",
        type=float,
        default=None,
        help="Head learning rate (overrides config)",
    )
    parser.add_argument(
        "--freeze-epochs",
        type=int,
        default=None,
        help="Epochs to freeze encoder (overrides config)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for checkpoints (overrides config)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory with train/val feature datasets",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=None,
        help="Enable FP16 training",
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable FP16 training",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cpu/cuda)",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)
    args = parse_args()

    # ── Load config ───────────────────────────────────────────────────────
    from src.models.trainer import TrainingConfig

    if args.config:
        config = TrainingConfig.from_yaml(args.config)
        logger.info(f"Loaded config from {args.config}")
    else:
        config = TrainingConfig()
        logger.info("Using default training config")

    # Apply CLI overrides
    if args.epochs is not None:
        config.num_train_epochs = args.epochs
    if args.batch_size is not None:
        config.per_device_train_batch_size = args.batch_size
    if args.encoder_lr is not None:
        config.encoder_learning_rate = args.encoder_lr
    if args.head_lr is not None:
        config.head_learning_rate = args.head_lr
    if args.freeze_epochs is not None:
        config.freeze_encoder_epochs = args.freeze_epochs
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    if args.no_fp16:
        config.fp16 = False
    elif args.fp16 is not None:
        config.fp16 = args.fp16
    if args.seed is not None:
        config.seed = args.seed

    device = args.device
    logger.info(f"Training config: epochs={config.num_train_epochs}, "
                f"batch={config.per_device_train_batch_size}, "
                f"encoder_lr={config.encoder_learning_rate}, "
                f"head_lr={config.head_learning_rate}, "
                f"freeze_epochs={config.freeze_encoder_epochs}")

    # ── Set seed ──────────────────────────────────────────────────────────
    import torch
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    # ── Load data ─────────────────────────────────────────────────────────
    data_dir = Path(args.data_dir) if args.data_dir else PROJECT_ROOT / "data" / "features"

    if not data_dir.exists():
        logger.error(f"Data directory {data_dir} not found. Run feature pipeline first.")
        sys.exit(1)

    from src.data.tokenizer_utils import MultiTaskDataset, MultiTaskCollator
    from torch.utils.data import DataLoader

    logger.info(f"Loading data from {data_dir}")

    train_ds = _load_dataset(data_dir / "train")
    val_ds = _load_dataset(data_dir / "val")

    if train_ds is None:
        logger.error("Could not load training dataset")
        sys.exit(1)

    collator = MultiTaskCollator()

    train_loader = DataLoader(
        train_ds,
        batch_size=config.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
    )

    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds,
            batch_size=config.per_device_eval_batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
        )

    # ── Build model ───────────────────────────────────────────────────────
    from src.models.model import MultiTaskConfig, MultiTaskSentimentModel

    if args.config:
        model_config = MultiTaskConfig.from_yaml(args.config)
    else:
        model_config = MultiTaskConfig()

    logger.info(f"Building model with encoder: {model_config.encoder_name}")
    model = MultiTaskSentimentModel(model_config)
    params = model.count_parameters()
    logger.info(f"Model parameters: {params['total']:,} total, "
                f"{params['encoder']:,} encoder, {params['heads']:,} heads")

    # ── Train ─────────────────────────────────────────────────────────────
    from src.models.trainer import MultiTaskTrainer

    trainer = MultiTaskTrainer(
        model=model,
        config=config,
        train_dataloader=train_loader,
        eval_dataloader=val_loader,
        device=device,
    )

    state = trainer.train()

    logger.info(f"Training complete! Best metric: {state.best_metric:.4f} "
                f"at epoch {state.best_epoch}")

    # ── Evaluate ──────────────────────────────────────────────────────────
    if val_loader is not None:
        from src.evaluation.evaluator import MultiTaskEvaluator

        logger.info("Running final evaluation...")
        evaluator = MultiTaskEvaluator()

        # Load best model
        best_path = Path(config.output_dir) / "best"
        if best_path.exists():
            model = MultiTaskSentimentModel.load(best_path)
            model.to(device or "cpu")
            model.eval()

        # Collect predictions
        all_sent_true, all_sent_pred = [], []
        all_emo_true, all_emo_pred = [], []

        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device or "cpu") for k, v in batch.items()}
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )

                if "sentiment_labels" in batch:
                    mask = batch.get("sentiment_mask", batch["sentiment_labels"] != -1)
                    if mask.any():
                        preds = outputs["sentiment_logits"][mask].argmax(-1)
                        all_sent_pred.extend(preds.cpu().tolist())
                        all_sent_true.extend(batch["sentiment_labels"][mask].cpu().tolist())

                if "emotion_labels" in batch:
                    mask = batch.get("emotion_mask", batch["emotion_labels"] != -1)
                    if mask.any():
                        preds = outputs["emotion_logits"][mask].argmax(-1)
                        all_emo_pred.extend(preds.cpu().tolist())
                        all_emo_true.extend(batch["emotion_labels"][mask].cpu().tolist())

        report = evaluator.evaluate(
            sentiment_true=all_sent_true if all_sent_true else None,
            sentiment_pred=all_sent_pred if all_sent_pred else None,
            emotion_true=all_emo_true if all_emo_true else None,
            emotion_pred=all_emo_pred if all_emo_pred else None,
        )

        report_path = Path(config.output_dir) / "evaluation_report.json"
        report.save(report_path)
        logger.info(f"Evaluation report saved to {report_path}")

        if report.overall_sentiment:
            logger.info(f"Sentiment F1 (weighted): {report.overall_sentiment.weighted_f1:.4f}")
        if report.overall_emotion:
            logger.info(f"Emotion F1 (weighted): {report.overall_emotion.weighted_f1:.4f}")


def _load_dataset(path: Path):
    """Load a MultiTaskDataset from Arrow files or Parquet."""
    from src.data.tokenizer_utils import MultiTaskDataset

    try:
        import pyarrow.parquet as pq

        if (path / "data.parquet").exists():
            table = pq.read_table(path / "data.parquet")
            df = table.to_pandas()
        elif path.exists() and list(path.glob("*.arrow")):
            from datasets import load_from_disk
            ds = load_from_disk(str(path))
            df = ds.to_pandas()
        else:
            return None

        return MultiTaskDataset(
            input_ids=df["input_ids"].tolist(),
            attention_mask=df["attention_mask"].tolist(),
            sentiment_labels=df["sentiment_labels"].tolist() if "sentiment_labels" in df else None,
            emotion_labels=df["emotion_labels"].tolist() if "emotion_labels" in df else None,
        )
    except Exception as e:
        logging.getLogger(__name__).warning(f"Could not load dataset from {path}: {e}")
        return None


if __name__ == "__main__":
    main()
