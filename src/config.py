"""Centralized configuration for the CardShield platform.

Reads environment variables from a local `.env` file when present.
Never hardcodes secrets or database credentials.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_dir(env_key: str, default_relative: str) -> Path:
    """Resolve a directory path from environment variable or project default."""
    raw = os.getenv(env_key, default_relative)
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


RAW_DATA_DIR: Path = _resolve_dir("RAW_DATA_DIR", "data/raw")
PROCESSED_DATA_DIR: Path = _resolve_dir("PROCESSED_DATA_DIR", "data/processed")
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
SQL_DIR: Path = PROJECT_ROOT / "sql"

# Dataset A: IEEE-CIS Fraud Detection (independent from Dataset B)
IEEE_DIR: Path = RAW_DATA_DIR / "ieee_cis"
IEEE_TRAIN_TRANSACTION: Path = IEEE_DIR / "train_transaction.csv"
IEEE_TRAIN_IDENTITY: Path = IEEE_DIR / "train_identity.csv"

# Dataset B: UCI Default of Credit Card Clients (independent from Dataset A)
UCI_DIR: Path = RAW_DATA_DIR / "uci_credit"
UCI_CREDIT_XLS: Path = UCI_DIR / "default_of_credit_card_clients.xls"
UCI_CREDIT_CSV: Path = UCI_DIR / "default_of_credit_card_clients.csv"

RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()


@dataclass(frozen=True)
class DatabaseConfig:
    """PostgreSQL connection parameters sourced from environment variables."""

    host: str = os.getenv("POSTGRES_HOST", "localhost")
    port: int = int(os.getenv("POSTGRES_PORT", "5432"))
    database: str = os.getenv("POSTGRES_DB", "cardshield")
    user: str = os.getenv("POSTGRES_USER", "postgres")
    password: str = os.getenv("POSTGRES_PASSWORD", "")

    def build_url(self) -> str:
        """Build a SQLAlchemy PostgreSQL URL without printing credentials."""
        from sqlalchemy.engine import URL

        return URL.create(
            drivername="postgresql+psycopg2",
            username=self.user,
            password=self.password,
            host=self.host,
            port=self.port,
            database=self.database,
        ).render_as_string(hide_password=False)


def configure_logging(name: str = "cardshield") -> logging.Logger:
    """Configure and return a structured console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    return logger
