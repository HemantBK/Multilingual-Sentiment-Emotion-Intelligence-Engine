#!/usr/bin/env python3
"""Download all datasets and the fastText LID model.

Usage:
    python scripts/download_all.py                     # Download priority 1-3 datasets
    python scripts/download_all.py --priority 2        # Only priority 1-2
    python scripts/download_all.py --skip-github       # Skip GitHub clones
    python scripts/download_all.py --skip-fasttext     # Skip fastText model
    python scripts/download_all.py --verify            # Only verify existing downloads
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import PROJECT_ROOT as PROJ_ROOT
from src.data.ingest import download_all_datasets, verify_downloads


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Quiet noisy libraries
    logging.getLogger("datasets").setLevel(logging.WARNING)
    logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
    logging.getLogger("filelock").setLevel(logging.WARNING)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download all datasets for the multilingual sentiment pipeline."
    )
    parser.add_argument(
        "--priority",
        type=int,
        default=3,
        help="Max priority level to download (1=must-have, 2=important, 3=nice-to-have). Default: 3",
    )
    parser.add_argument(
        "--skip-github",
        action="store_true",
        help="Skip cloning GitHub datasets (requires git).",
    )
    parser.add_argument(
        "--skip-fasttext",
        action="store_true",
        help="Skip downloading the fastText LID model (~126 MB).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only verify that datasets exist, don't download.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # ── Verify-only mode ─────────────────────────────────────────────────
    if args.verify:
        logger.info("Verifying existing downloads...")
        results = verify_downloads()

        print("\n" + "=" * 60)
        print("DOWNLOAD VERIFICATION")
        print("=" * 60)

        all_ok = True
        for name, exists in results.items():
            status = "OK" if exists else "MISSING"
            marker = "+" if exists else "-"
            print(f"  [{marker}] {name}: {status}")
            if not exists:
                all_ok = False

        print("=" * 60)
        if all_ok:
            print("All datasets present!")
        else:
            print("Some datasets are missing. Run without --verify to download.")
            sys.exit(1)
        return

    # ── Download mode ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("MULTILINGUAL SENTIMENT PIPELINE - DATA DOWNLOAD")
    print("=" * 60)
    print(f"  Priority level: <= {args.priority}")
    print(f"  Skip GitHub:    {args.skip_github}")
    print(f"  Skip fastText:  {args.skip_fasttext}")
    print("=" * 60 + "\n")

    start_time = datetime.now(timezone.utc)

    stats = download_all_datasets(
        max_priority=args.priority,
        skip_github=args.skip_github,
        skip_fasttext=args.skip_fasttext,
    )

    elapsed = datetime.now(timezone.utc) - start_time

    # ── Print summary ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)

    successes = 0
    failures = 0
    for name, info in stats.items():
        status = info.get("status", "unknown")
        if "failed" in status:
            print(f"  [FAIL] {name}: {status}")
            failures += 1
        else:
            print(f"  [ OK ] {name}: {status}")
            successes += 1

    print("=" * 60)
    print(f"  Success: {successes}, Failed: {failures}")
    print(f"  Elapsed: {elapsed}")
    print("=" * 60)

    # Save download manifest
    manifest_path = PROJ_ROOT / "data" / "raw" / "download_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "download_time": start_time.isoformat(),
        "elapsed_seconds": elapsed.total_seconds(),
        "priority": args.priority,
        "datasets": stats,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    logger.info(f"Download manifest saved to {manifest_path}")

    if failures > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
