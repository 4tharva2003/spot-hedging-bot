"""Telegram application wiring: services, handlers and the risk monitor."""

from __future__ import annotations

import json
import logging

from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
)

from ..config import DATA_DIR, Settings
from ..exchanges.manager import ExchangeManager
from ..hedging.engine import AlertEvent, RiskEngine, RiskMonitor, RiskReport
from ..portfolio.journal import TradeJournal
from ..portfolio.models import Portfolio
from ..risk.alerts import AlertStore, CustomAlert
from ..risk.thresholds import RiskThresholds, ThresholdStore
from . import formatters as fmt
from . import handlers
from .keyboards import back_and_refresh, hedge_proposal_keyboard

logger = logging.getLogger(__name__)

SUBSCRIBERS_FILE = DATA_DIR / "subscribers.json"

COMMANDS = {
    "start": handlers.cmd_start,
    "help": handlers.cmd_help,
    "monitor_risk": handlers.cmd_monitor_risk,
    "monitoring": handlers.cmd_monitoring,
    "add": handlers.cmd_add,
    "positions": handlers.cmd_positions,
    "portfolio": handlers.cmd_portfolio,
    "risk": handlers.cmd_risk,
    "hedge": handlers.cmd_hedge,
    "hedge_now": handlers.cmd_hedge_now,
    "hedge_status": handlers.cmd_hedge_status,
    "hedge_history": handlers.cmd_hedge_history,
    "pnl": handlers.cmd_pnl,
    "stress": handlers.cmd_stress,
    "chart": handlers.cmd_chart,
    "summary": handlers.cmd_summary,
    "alert": handlers.cmd_alert,
    "alerts": handlers.cmd_alerts,
    "options": handlers.cmd_options,
    "auto_hedge": handlers.cmd_auto_hedge,
    "set_threshold": handlers.cmd_set_threshold,
    # bonus features
    "forecast": handlers.cmd_forecast,
    "hedge_portfolio": handlers.cmd_hedge_portfolio,
    "strategy": handlers.cmd_strategy,
    "backtest": handlers.cmd_backtest,
    "report": handlers.cmd_report,
    "effectiveness": handlers.cmd_effectiveness,
}


def build_application(settings: Settings) -> Application:
    portfolio = Portfolio(DATA_DIR / "portfolio.json")
    exchanges = ExchangeManager()
    journal = TradeJournal(DATA_DIR / "journal.json")
    alert_store = AlertStore(DATA_DIR / "alerts.json")
    thresholds = ThresholdStore(
        DATA_DIR / "thresholds.json",
        RiskThresholds(
            max_delta_usd=settings.max_delta_usd,
            max_var_pct=settings.max_var_pct,
        ),
    )
    engine = RiskEngine(portfolio, exchanges, thresholds, journal=journal,
                        risk_free_rate=settings.risk_free_rate)

    subscribers = set()
    if SUBSCRIBERS_FILE.exists():
        subscribers = set(json.loads(SUBSCRIBERS_FILE.read_text()))

    def save_subscribers() -> None:
        SUBSCRIBERS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SUBSCRIBERS_FILE.write_text(json.dumps(sorted(subscribers)))

    application = ApplicationBuilder().token(settings.telegram_token).build()

    async def broadcast(text: str, keyboard=None) -> None:
        for chat_id in list(subscribers):
            try:
                await application.bot.send_message(
                    chat_id, text, parse_mode=ParseMode.HTML, reply_markup=keyboard
                )
            except Exception as err:  # noqa: BLE001 - one bad chat shouldn't stop others
                logger.warning("Failed to notify chat %s: %s", chat_id, err)

    async def notify_alert(event: AlertEvent) -> None:
        """Push breach/rebalance alerts (with action buttons) to subscribers."""
        app_ctx: handlers.AppContext = application.bot_data["ctx"]
        text = fmt.fmt_alert(event, thresholds.thresholds, portfolio)
        keyboard = None
        if event.proposed:
            entries = handlers.stash_proposals(app_ctx, event.proposed)
            keyboard = hedge_proposal_keyboard(entries)
        await broadcast(text, keyboard)

    async def notify_custom_alert(alert: CustomAlert, observed: float) -> None:
        unit = "%" if alert.metric == "var" else " USD"
        try:
            await application.bot.send_message(
                alert.chat_id,
                f"🔔 <b>Custom alert triggered</b>\n\n{alert.describe()}\n"
                f"Observed: <b>{observed:,.2f}{unit}</b>\n\n"
                f"<i>This was a one-shot alert and has been removed. "
                f"Re-arm it with /alert.</i>",
                parse_mode=ParseMode.HTML,
            )
        except Exception as err:  # noqa: BLE001
            logger.warning("Failed to send custom alert to %s: %s", alert.chat_id, err)

    async def send_summary(report: RiskReport) -> None:
        """Periodic risk summary pushed to all subscribers."""
        hours = thresholds.thresholds.summary_interval_hours
        text = (f"🕐 <b>Periodic risk summary</b> (every {hours:g}h — "
                f"configure with /summary)\n\n"
                + fmt.fmt_report(report, thresholds.thresholds))
        await broadcast(text, back_and_refresh("dash:refresh"))

    monitor = RiskMonitor(
        engine, settings.monitor_interval, notify_alert,
        alert_store=alert_store, on_custom_alert=notify_custom_alert,
        on_summary=send_summary,
    )

    application.bot_data["ctx"] = handlers.AppContext(
        settings=settings,
        portfolio=portfolio,
        exchanges=exchanges,
        engine=engine,
        monitor=monitor,
        subscribers=subscribers,
        pending_proposals={},
        save_subscribers=save_subscribers,
        journal=journal,
        alert_store=alert_store,
    )

    async def post_init(app: Application) -> None:
        monitor.start()
        logger.info("Risk monitor started (interval=%ss, auth=%s)",
                    settings.monitor_interval,
                    "restricted" if settings.allowed_user_ids else "open")

    async def post_shutdown(app: Application) -> None:
        await monitor.stop()
        await exchanges.close()

    application.post_init = post_init
    application.post_shutdown = post_shutdown

    # Every handler goes through the authorization guard.
    for command, callback in COMMANDS.items():
        application.add_handler(CommandHandler(command, handlers.restricted(callback)))
    application.add_handler(CallbackQueryHandler(handlers.restricted(handlers.on_callback)))

    return application
