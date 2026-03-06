.PHONY: help install install-dev lint format type-check test test-cov clean \
       download-data run-api run-frontend run-mlflow docker-build docker-run \
       eda preprocess validate-data

# ── Default target ───────────────────────────────────────────────────────────
help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ── Setup ────────────────────────────────────────────────────────────────────
install: ## Install production dependencies
	pip install -e .

install-dev: ## Install all dependencies (production + dev + test)
	pip install -e ".[dev,load-test]"
	pre-commit install

# ── Code Quality ─────────────────────────────────────────────────────────────
lint: ## Run linter (ruff)
	ruff check src/ tests/

format: ## Format code (ruff)
	ruff format src/ tests/
	ruff check --fix src/ tests/

type-check: ## Run type checker (mypy)
	mypy src/

# ── Testing ──────────────────────────────────────────────────────────────────
test: ## Run all tests
	pytest tests/ -v

test-unit: ## Run unit tests only
	pytest tests/unit/ -v

test-integration: ## Run integration tests only
	pytest tests/integration/ -v -m integration

test-model: ## Run model behavioral tests
	pytest tests/model/ -v -m model

test-cov: ## Run tests with coverage report
	pytest tests/ --cov=src --cov-report=html --cov-report=term-missing

load-test: ## Run load tests with Locust
	locust -f locustfile.py --host=http://localhost:7860

# ── Data Pipeline ────────────────────────────────────────────────────────────
download-data: ## Download all datasets
	python scripts/download_all.py

preprocess: ## Run preprocessing pipeline
	python -m src.data.preprocess

validate-data: ## Run Great Expectations data validation
	python -m src.data.validation

eda: ## Generate EDA report
	jupyter nbconvert --execute notebooks/01_eda.ipynb --to html --output-dir reports/

# ── Serving ──────────────────────────────────────────────────────────────────
run-api: ## Start FastAPI server
	uvicorn src.api.main:app --host 0.0.0.0 --port 7860 --reload

run-frontend: ## Start Gradio frontend
	python -m src.frontend.app

run-mlflow: ## Start MLflow tracking server
	mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --port 5000

# ── Docker ───────────────────────────────────────────────────────────────────
docker-build: ## Build Docker image
	docker build -t multilingual-sentiment-pipeline .

docker-run: ## Run Docker container
	docker run -p 7860:7860 --env-file .env multilingual-sentiment-pipeline

# ── Cleanup ──────────────────────────────────────────────────────────────────
clean: ## Remove build artifacts, caches, and generated files
	rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
