"""Dataset download and ingestion orchestrator.

Downloads all registered datasets from HuggingFace and GitHub, validates
them, and saves raw copies as Parquet files in data/raw/.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from tqdm import tqdm

from src.config.dataset_registry import (
    ALL_DATASETS,
    DatasetConfig,
    DatasetSource,
    get_huggingface_datasets,
)
from src.config.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_huggingface_dataset(config: DatasetConfig) -> DatasetDict | Dataset:
    """Download a single dataset from HuggingFace Hub.

    Args:
        config: Dataset configuration from the registry.

    Returns:
        The loaded HuggingFace Dataset or DatasetDict.
    """
    logger.info(f"Downloading {config.name} from {config.source_id}...")

    kwargs: dict = {}
    if config.subset:
        kwargs["name"] = config.subset

    try:
        ds = load_dataset(config.source_id, **kwargs, trust_remote_code=True)
    except Exception as e:
        logger.error(f"Failed to download {config.name}: {e}")
        raise

    return ds


def clone_github_dataset(config: DatasetConfig, clone_dir: Path | None = None) -> Path:
    """Clone a GitHub repository containing a dataset.

    Args:
        config: Dataset configuration from the registry.
        clone_dir: Directory to clone into. Defaults to data/raw/github/{name}.

    Returns:
        Path to the cloned repository.
    """
    if clone_dir is None:
        clone_dir = RAW_DATA_DIR / "github" / config.name

    if clone_dir.exists():
        logger.info(f"GitHub repo {config.name} already cloned at {clone_dir}")
        return clone_dir

    repo_url = f"https://github.com/{config.source_id}.git"
    logger.info(f"Cloning {config.name} from {repo_url}...")

    clone_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(clone_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to clone {config.name}: {e.stderr}")
        raise

    return clone_dir


def dataset_to_parquet(
    ds: Dataset | DatasetDict,
    config: DatasetConfig,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Save a HuggingFace Dataset to Parquet files.

    Args:
        ds: The HuggingFace Dataset or DatasetDict.
        config: Dataset configuration.
        output_dir: Output directory. Defaults to data/raw/{name}/.

    Returns:
        Dict mapping split names to output file paths.
    """
    if output_dir is None:
        output_dir = RAW_DATA_DIR / config.name

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files: dict[str, Path] = {}

    if isinstance(ds, DatasetDict):
        splits = ds
    else:
        splits = {"train": ds}

    for split_name, split_data in splits.items():
        # Apply sample cap if configured
        if config.max_samples and len(split_data) > config.max_samples:
            logger.info(
                f"Sampling {config.max_samples} from {len(split_data)} "
                f"rows in {config.name}/{split_name}"
            )
            split_data = split_data.shuffle(seed=42).select(range(config.max_samples))

        output_path = output_dir / f"{split_name}.parquet"
        split_data.to_parquet(str(output_path))
        saved_files[split_name] = output_path

        logger.info(
            f"  Saved {config.name}/{split_name}: "
            f"{len(split_data)} rows -> {output_path}"
        )

    return saved_files


def log_dataset_stats(config: DatasetConfig, ds: Dataset | DatasetDict) -> dict:
    """Log and return statistics about a downloaded dataset.

    Returns:
        Dict with dataset statistics.
    """
    stats: dict = {
        "name": config.name,
        "source": config.source_id,
        "task": config.task,
        "languages": config.languages,
    }

    if isinstance(ds, DatasetDict):
        stats["splits"] = {}
        for split_name, split_data in ds.items():
            split_stats = {
                "rows": len(split_data),
                "columns": list(split_data.column_names),
            }
            stats["splits"][split_name] = split_stats
            logger.info(
                f"  {config.name}/{split_name}: {len(split_data)} rows, "
                f"columns: {split_data.column_names}"
            )
    else:
        stats["rows"] = len(ds)
        stats["columns"] = list(ds.column_names)
        logger.info(f"  {config.name}: {len(ds)} rows, columns: {ds.column_names}")

    return stats


def download_fasttext_model(output_path: Path | None = None) -> Path:
    """Download the fastText language identification model.

    Args:
        output_path: Where to save lid.176.bin. Defaults to models/lid.176.bin.

    Returns:
        Path to the downloaded model.
    """
    if output_path is None:
        output_path = PROJECT_ROOT / "models" / "lid.176.bin"

    if output_path.exists():
        logger.info(f"fastText LID model already exists at {output_path}")
        return output_path

    import requests

    url = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
    logger.info(f"Downloading fastText LID model (~126 MB) from {url}...")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    with open(output_path, "wb") as f, tqdm(
        total=total_size, unit="B", unit_scale=True, desc="lid.176.bin"
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))

    logger.info(f"fastText LID model saved to {output_path}")
    return output_path


def download_all_datasets(
    max_priority: int = 3,
    skip_github: bool = False,
    skip_fasttext: bool = False,
) -> dict[str, dict]:
    """Download all registered datasets.

    Args:
        max_priority: Only download datasets with priority <= this value.
        skip_github: Skip GitHub-cloned datasets (requires git).
        skip_fasttext: Skip fastText LID model download.

    Returns:
        Dict mapping dataset names to their statistics.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_stats: dict[str, dict] = {}

    # ── HuggingFace datasets ─────────────────────────────────────────────
    hf_datasets = [
        d
        for d in get_huggingface_datasets()
        if d.priority <= max_priority
    ]

    logger.info(f"Downloading {len(hf_datasets)} HuggingFace datasets (priority <= {max_priority})...")

    for config in tqdm(hf_datasets, desc="HuggingFace datasets"):
        output_dir = RAW_DATA_DIR / config.name
        if output_dir.exists() and any(output_dir.glob("*.parquet")):
            logger.info(f"Skipping {config.name} (already downloaded)")
            # Load stats from existing parquet
            all_stats[config.name] = {
                "name": config.name,
                "status": "skipped (exists)",
            }
            continue

        try:
            ds = download_huggingface_dataset(config)
            stats = log_dataset_stats(config, ds)
            dataset_to_parquet(ds, config)
            stats["status"] = "success"
            all_stats[config.name] = stats
        except Exception as e:
            logger.error(f"Failed to download {config.name}: {e}")
            all_stats[config.name] = {
                "name": config.name,
                "status": f"failed: {e}",
            }

    # ── GitHub datasets ──────────────────────────────────────────────────
    if not skip_github:
        github_datasets = [
            d
            for d in ALL_DATASETS
            if d.source == DatasetSource.GITHUB and d.priority <= max_priority
        ]

        if github_datasets:
            logger.info(f"Cloning {len(github_datasets)} GitHub datasets...")

            for config in tqdm(github_datasets, desc="GitHub datasets"):
                try:
                    clone_path = clone_github_dataset(config)
                    all_stats[config.name] = {
                        "name": config.name,
                        "status": "cloned",
                        "path": str(clone_path),
                    }
                except Exception as e:
                    logger.error(f"Failed to clone {config.name}: {e}")
                    all_stats[config.name] = {
                        "name": config.name,
                        "status": f"failed: {e}",
                    }

    # ── fastText LID model ───────────────────────────────────────────────
    if not skip_fasttext:
        try:
            ft_path = download_fasttext_model()
            all_stats["fasttext_lid"] = {
                "name": "fasttext_lid",
                "status": "success",
                "path": str(ft_path),
            }
        except Exception as e:
            logger.error(f"Failed to download fastText LID model: {e}")
            all_stats["fasttext_lid"] = {
                "name": "fasttext_lid",
                "status": f"failed: {e}",
            }

    return all_stats


def verify_downloads() -> dict[str, bool]:
    """Verify that all expected datasets have been downloaded.

    Returns:
        Dict mapping dataset names to whether they exist.
    """
    results: dict[str, bool] = {}

    for config in ALL_DATASETS:
        if config.source == DatasetSource.HUGGINGFACE:
            dataset_dir = RAW_DATA_DIR / config.name
            exists = dataset_dir.exists() and any(dataset_dir.glob("*.parquet"))
        else:
            dataset_dir = RAW_DATA_DIR / "github" / config.name
            exists = dataset_dir.exists()

        results[config.name] = exists

    # Check fastText model
    ft_path = PROJECT_ROOT / "models" / "lid.176.bin"
    results["fasttext_lid"] = ft_path.exists()

    return results
