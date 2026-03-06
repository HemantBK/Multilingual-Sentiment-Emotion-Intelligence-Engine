"""Application settings loaded from environment variables."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root is two levels up from this file (src/config/settings.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application configuration.

    All settings can be overridden via environment variables or a .env file.
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──────────────────────────────────────────────────────────
    app_name: str = "multilingual-sentiment-pipeline"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = True
    log_level: str = "INFO"
    log_format: str = "json"  # "json" or "console"

    # ── API ──────────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 7860
    api_workers: int = 1
    api_key: str = ""  # Empty = no auth required
    rate_limit: str = "60/minute"
    cors_origins: str = "*"

    # ── Model ────────────────────────────────────────────────────────────────
    model_dir: str = "models/onnx"
    sentiment_model_id: str = "FacebookAI/xlm-roberta-base"
    emotion_model_id: str = "MilaNLProc/xlm-emo-t"
    codeswitching_adapter_dir: str = "models/hinglish_adapter"
    fasttext_model_path: str = "models/lid.176.bin"
    max_input_length: int = 1000
    max_batch_size: int = 32
    max_seq_length: int = 128
    use_onnx: bool = True
    use_quantized: bool = True

    # ── MLflow ───────────────────────────────────────────────────────────────
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment_name: str = "multilingual-sentiment"

    # ── Monitoring ───────────────────────────────────────────────────────────
    drift_detection_window: int = 100
    drift_threshold: float = 0.05

    # ── Feedback ─────────────────────────────────────────────────────────────
    feedback_dir: str = "data/feedback"
    retraining_threshold: int = 500

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key)

    @property
    def model_dir_path(self) -> Path:
        return PROJECT_ROOT / self.model_dir

    @property
    def feedback_dir_path(self) -> Path:
        return PROJECT_ROOT / self.feedback_dir


# Singleton instance
settings = Settings()
