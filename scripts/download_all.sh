#!/usr/bin/env bash
# One-command full data download.
# Reproduces the entire data download from scratch.
#
# Usage:
#   bash scripts/download_all.sh             # Download everything
#   bash scripts/download_all.sh --verify    # Only verify

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo "Multilingual Sentiment Pipeline - Data Setup"
echo "============================================"
echo "Project root: $PROJECT_ROOT"
echo ""

# Ensure we're in the project root
cd "$PROJECT_ROOT"

# Check Python is available
if ! command -v python &> /dev/null; then
    echo "ERROR: Python not found. Please install Python 3.11+."
    exit 1
fi

# Check if the package is installed
if ! python -c "import src" 2>/dev/null; then
    echo "Package not installed. Installing..."
    pip install -e "." --quiet
fi

# Run the download script
python scripts/download_all.py "$@"

echo ""
echo "Done! Raw data is in data/raw/"
echo "Next step: Run EDA with 'jupyter notebook notebooks/01_eda.ipynb'"
