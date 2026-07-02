"""Application configuration loaded from environment / .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import FrozenSet

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / "logs"

load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    telegram_token: str
    monitor_interval: int
    max_delta_usd: float
    max_var_pct: float
    risk_free_rate: float
    # Telegram user IDs allowed to use the bot. Empty = open access (demo).
    allowed_user_ids: FrozenSet[int] = field(default_factory=frozenset)

    @classmethod
    def from_env(cls) -> "Settings":
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not token:
            raise RuntimeError(
                "TELEGRAM_BOT_TOKEN is not set. Copy .env.example to .env and "
                "add the token you received from @BotFather."
            )
        allowed = frozenset(
            int(uid) for uid in os.getenv("ALLOWED_USER_IDS", "").split(",")
            if uid.strip().isdigit()
        )
        return cls(
            telegram_token=token,
            monitor_interval=int(os.getenv("MONITOR_INTERVAL", "60")),
            max_delta_usd=float(os.getenv("MAX_DELTA_USD", "10000")),
            max_var_pct=float(os.getenv("MAX_VAR_PCT", "5.0")),
            risk_free_rate=float(os.getenv("RISK_FREE_RATE", "0.05")),
            allowed_user_ids=allowed,
        )
