"""Entry point: python main.py"""

import asyncio
import logging
import sys
from logging.handlers import RotatingFileHandler

from src.config import LOG_DIR, Settings
from src.tg.bot import build_application


def _setup_logging() -> None:
    """Console + rotating file logs (logs/bot.log, 5×2MB)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_handler = RotatingFileHandler(LOG_DIR / "bot.log", maxBytes=2_000_000,
                                       backupCount=5, encoding="utf-8")
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=[console, file_handler])
    logging.getLogger("httpx").setLevel(logging.WARNING)


def main() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    _setup_logging()

    settings = Settings.from_env()
    application = build_application(settings)
    print("Spot Exposure Hedging Bot is running. Press Ctrl+C to stop.")
    application.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
