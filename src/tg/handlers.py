"""Telegram command and callback handlers.

The UI leans on inline keyboards and message editing: dashboards refresh
in-place, hedge proposals carry Hedge Now / 50% / TWAP buttons plus
View Analytics and Adjust Threshold quick actions, and menus navigate by
editing the same message rather than flooding the chat.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, Set

import numpy as np
from telegram import Update
from telegram.constants import ParseMode
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from ..config import Settings
from ..exchanges.manager import ExchangeManager
from ..hedging.engine import ALL_STRATEGIES, RiskEngine, RiskMonitor
from ..hedging.strategies import HedgeProposal
from ..portfolio.journal import TradeJournal
from ..portfolio.models import SPOT, Portfolio, Position
from ..risk import attribution
from ..risk.alerts import AlertStore, parse_alert
from ..risk.metrics import log_returns
from . import charts
from . import formatters as fmt
from . import keyboards as kb

logger = logging.getLogger(__name__)

TWAP_SLICES = 4
TWAP_INTERVAL_S = 30

STRATEGY_ALIASES = {
    "perp": ["perp"],
    "put": ["protective_put"],
    "puts": ["protective_put"],
    "call": ["covered_call"],
    "calls": ["covered_call"],
    "collar": ["collar"],
    "all": ["perp", "protective_put", "covered_call", "collar"],
}


@dataclass
class AppContext:
    """Shared services stored in application.bot_data["ctx"]."""
    settings: Settings
    portfolio: Portfolio
    exchanges: ExchangeManager
    engine: RiskEngine
    monitor: RiskMonitor
    subscribers: Set[int]
    pending_proposals: Dict[str, HedgeProposal]
    save_subscribers: callable
    journal: TradeJournal = None
    alert_store: AlertStore = None
    background_tasks: set = field(default_factory=set)


def _ctx(context: ContextTypes.DEFAULT_TYPE) -> AppContext:
    return context.application.bot_data["ctx"]


def restricted(func):
    """Authorization guard: if ALLOWED_USER_IDS is configured, only those
    Telegram users may issue commands or press buttons."""
    @functools.wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        app = _ctx(context)
        allowed = app.settings.allowed_user_ids
        user = update.effective_user
        if allowed and (user is None or user.id not in allowed):
            logger.warning("Unauthorized access attempt from user %s (%s)",
                           user.id if user else "?", user.username if user else "?")
            if update.callback_query:
                await update.callback_query.answer("⛔ Not authorized.", show_alert=True)
            elif update.effective_message:
                await update.effective_message.reply_text(
                    "⛔ You are not authorized to use this bot.")
            return None
        return await func(update, context)
    return wrapper


def stash_proposals(app: AppContext, proposals) -> list:
    """Store proposals for button confirmation; returns keyboard entries."""
    entries = []
    for p in proposals:
        token = uuid.uuid4().hex[:10]
        app.pending_proposals[token] = p
        lead = p.orders[0]
        label = f"{p.label} ({lead.side} {lead.size:g})"
        entries.append((token, label, p.strategy == "perp"))
    return entries


async def _reply(update: Update, text: str, keyboard=None) -> None:
    await update.effective_message.reply_text(
        text, parse_mode=ParseMode.HTML, reply_markup=keyboard
    )


# -- commands -----------------------------------------------------------------

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    app = _ctx(context)
    chat_id = update.effective_chat.id
    if chat_id not in app.subscribers:
        app.subscribers.add(chat_id)
        app.save_subscribers()
    await _reply(update, fmt.WELCOME, kb.main_menu())


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _reply(update, fmt.HELP, kb.main_menu())


async def cmd_monitor_risk(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/monitor_risk <asset> <position_size> <risk_threshold>

    Configures the monitoring service for one asset: (re)sets the tracked
    spot position, sets the per-asset delta limit, and starts the service.
    """
    app = _ctx(context)
    args = context.args or []
    usage = ("Usage: <code>/monitor_risk ASSET POSITION_SIZE RISK_THRESHOLD_USD</code>\n"
             "e.g. <code>/monitor_risk BTC 0.5 5000</code> — monitor 0.5 BTC, alert "
             "when |net delta| &gt; $5,000")
    if len(args) != 3:
        await _reply(update, usage)
        return
    asset = args[0].upper().replace("/USDT", "")
    try:
        size = float(args[1])
        threshold = float(args[2])
        if size == 0 or threshold <= 0:
            raise ValueError
    except ValueError:
        await _reply(update, usage)
        return

    try:
        price = await app.exchanges.get_spot_price(asset)
    except Exception as err:  # noqa: BLE001
        await _reply(update, f"❌ Could not fetch a price for <b>{asset}/USDT</b>: {err}")
        return

    # Replace any previously tracked spot position for this asset.
    for pos in list(app.portfolio.by_kind(SPOT)):
        if pos.base_asset == asset:
            app.portfolio.remove(pos.id)
    app.portfolio.add(Position(
        symbol=f"{asset}/USDT",
        side="long" if size > 0 else "short",
        size=abs(size),
        entry_price=price,
    ))
    app.engine.thresholds.set_asset_limit(asset, threshold)
    app.engine.thresholds.update(monitoring_enabled=True)
    app.monitor.start()

    chat_id = update.effective_chat.id
    if chat_id not in app.subscribers:
        app.subscribers.add(chat_id)
        app.save_subscribers()

    exposure = abs(size) * price
    await _reply(
        update,
        f"🖥 <b>Monitoring service configured</b>\n\n"
        f"Asset: <b>{asset}</b> — {'long' if size > 0 else 'short'} {abs(size):g} "
        f"@ {fmt.usd(price)} (exposure {fmt.usd(exposure)})\n"
        f"Delta limit: {fmt.usd(threshold)}\n"
        f"Check interval: {app.settings.monitor_interval}s\n\n"
        + ("⚠️ Current exposure already exceeds the limit — expect an alert on "
           "the next cycle." if exposure > threshold else
           "You will be alerted when |net delta| exceeds the limit."),
        kb.main_menu(),
    )


async def cmd_monitoring(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/monitoring on|off|status — Start/Stop/inspect the monitoring service."""
    app = _ctx(context)
    arg = (context.args[0].lower() if context.args else "status")
    if arg == "on":
        app.engine.thresholds.update(monitoring_enabled=True)
        app.monitor.start()
        await _reply(update, "🟢 Risk monitoring service <b>started</b>.")
    elif arg == "off":
        app.engine.thresholds.update(monitoring_enabled=False)
        await _reply(update, "🔴 Risk monitoring service <b>stopped</b>. "
                             "Positions are kept; restart with /monitoring on.")
    else:
        await _reply(update, fmt.fmt_monitor_status(
            app.engine.thresholds.thresholds, app.settings.monitor_interval,
            app.monitor.running, app.engine.last_report,
        ))


async def cmd_add(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/add SYMBOL SIZE [ENTRY_PRICE] — e.g. /add BTC 0.5 or /add ETH -10 3200"""
    app = _ctx(context)
    args = context.args or []
    if len(args) < 2:
        await _reply(update, "Usage: <code>/add SYMBOL SIZE [ENTRY_PRICE]</code>\n"
                             "e.g. <code>/add BTC 0.5</code> (negative size = short)")
        return
    asset = args[0].upper().replace("/USDT", "")
    try:
        size = float(args[1])
        if size == 0:
            raise ValueError
    except ValueError:
        await _reply(update, "SIZE must be a non-zero number.")
        return

    symbol = f"{asset}/USDT"
    try:
        price = float(args[2]) if len(args) > 2 else await app.exchanges.get_spot_price(asset)
    except Exception as err:  # noqa: BLE001
        await _reply(update, f"❌ Could not fetch a price for <b>{symbol}</b>: {err}")
        return

    pos = app.portfolio.add(Position(
        symbol=symbol,
        side="long" if size > 0 else "short",
        size=abs(size),
        entry_price=price,
        kind=SPOT,
    ))
    await _reply(
        update,
        f"✅ Tracking <b>{pos.side} {pos.size:g} {symbol}</b> @ {fmt.usd(price)} "
        f"(notional {fmt.usd(pos.notional(price))}).\n"
        f"The risk monitor now includes this position.",
        kb.main_menu(),
    )


async def cmd_positions(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    app = _ctx(context)
    positions = app.portfolio.all()
    await _reply(update, fmt.fmt_positions(positions), kb.positions_keyboard(positions))


async def cmd_portfolio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    app = _ctx(context)
    msg = await update.effective_message.reply_text("⏳ Computing live risk snapshot…")
    report = await app.engine.snapshot()
    await msg.edit_text(
        fmt.fmt_report(report, app.engine.thresholds.thresholds),
        parse_mode=ParseMode.HTML,
        reply_markup=kb.back_and_refresh("dash:refresh"),
    )


async def cmd_risk(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await cmd_portfolio(update, context)


async def cmd_hedge(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/hedge ASSET [STRATEGY] — build hedge proposals with full cost analysis."""
    app = _ctx(context)
    if not context.args:
        await _reply(update, "Usage: <code>/hedge ASSET [perp|put|call|collar|all]</code>, "
                             "e.g. <code>/hedge BTC collar</code>")
        return
    asset = context.args[0].upper()
    strategy_key = (context.args[1].lower() if len(context.args) > 1 else "all")
    strategies = STRATEGY_ALIASES.get(strategy_key)
    if strategies is None:
        await _reply(update, f"Unknown strategy <code>{strategy_key}</code>. "
                             "Use perp, put, call, collar or all.")
        return

    msg = await update.effective_message.reply_text(
        f"⏳ Building hedge proposals for {asset} (routing across venues)…")

    report = await app.engine.snapshot()
    if asset not in report.assets:
        await msg.edit_text(f"No tracked positions in {asset}. "
                            f"Add one with /monitor_risk or /add first.")
        return
    risk = report.assets[asset]
    proposals = await app.engine.propose_for_asset(asset, report,
                                                   strategies=strategies,
                                                   min_notional=1.0)
    if not proposals:
        await msg.edit_text(
            f"Could not construct a {strategy_key} hedge for {asset} — "
            f"net delta is {fmt.usd(risk.net_delta_usd)} "
            f"(options strategies need long exposure and a BTC/ETH asset)."
        )
        return

    entries = stash_proposals(app, proposals)
    lines = [f"🛠 <b>Hedge proposals for {asset}</b>",
             f"Net delta: {risk.net_delta_units:+.4f} {asset} "
             f"({fmt.usd(risk.net_delta_usd)})\n"]
    for p in proposals:
        lines.append(fmt.fmt_proposal(p))
        lines.append("")
    await msg.edit_text("\n".join(lines), parse_mode=ParseMode.HTML,
                        reply_markup=kb.hedge_proposal_keyboard(entries))


async def cmd_options(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    app = _ctx(context)
    asset = (context.args[0].upper() if context.args else "BTC")
    msg = await update.effective_message.reply_text(f"⏳ Fetching {asset} option chain from Deribit…")
    try:
        quotes = await app.exchanges.get_hedge_put_candidates(asset, count=5)
        await msg.edit_text(fmt.fmt_option_chain(asset, quotes), parse_mode=ParseMode.HTML)
    except Exception as err:  # noqa: BLE001
        await msg.edit_text(f"❌ Deribit request failed: {err}")


async def cmd_auto_hedge(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/auto_hedge on|off — or configure: /auto_hedge <strategy> <threshold>
    e.g. /auto_hedge perp 5000, /auto_hedge protective_put 8000."""
    app = _ctx(context)
    usage = ("Usage: <code>/auto_hedge on|off</code> or "
             "<code>/auto_hedge STRATEGY THRESHOLD</code>\n"
             f"Strategies: {', '.join(ALL_STRATEGIES)}\n"
             "e.g. <code>/auto_hedge perp 5000</code> — auto-hedge with perps "
             "when |net delta| &gt; $5,000")
    args = [a.lower() for a in (context.args or [])]
    if not args:
        await _reply(update, usage)
        return

    if args[0] in ("on", "off"):
        enabled = args[0] == "on"
        app.engine.thresholds.update(auto_hedge=enabled)
    elif args[0] in ALL_STRATEGIES and len(args) == 2:
        try:
            threshold = float(args[1])
            if threshold <= 0:
                raise ValueError
        except ValueError:
            await _reply(update, usage)
            return
        app.engine.thresholds.update(
            auto_hedge=True, auto_strategy=args[0], max_delta_usd=threshold,
        )
        enabled = True
    else:
        await _reply(update, usage)
        return

    t = app.engine.thresholds.thresholds
    await _reply(
        update,
        f"🤖 Auto-hedge <b>ON</b>\n"
        f"Strategy: <b>{t.auto_strategy}</b>\n"
        f"Delta threshold: {fmt.usd(t.max_delta_usd)}\n"
        f"Trades above {fmt.usd(t.large_trade_usd)} still require your "
        f"confirmation (paper fills)." if enabled else
        "👤 Auto-hedge <b>OFF</b> — you will be asked to confirm each hedge.",
    )


def _parse_window(text: str) -> tuple:
    """'24h' / '7d' / '4w' → (since_ts, label). Defaults to 7 days."""
    text = (text or "7d").lower()
    units = {"h": 3600, "d": 86400, "w": 7 * 86400}
    try:
        value, unit = float(text[:-1]), text[-1]
        seconds = value * units[unit]
    except (ValueError, KeyError):
        raise ValueError("timeframe must look like 24h, 7d or 4w")
    return time.time() - seconds, f"last {text}"


async def cmd_hedge_now(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/hedge_now ASSET SIZE — manually trigger an immediate perp hedge.
    Positive SIZE shorts the perp (hedges long exposure); negative goes long."""
    app = _ctx(context)
    usage = ("Usage: <code>/hedge_now ASSET SIZE</code>\n"
             "e.g. <code>/hedge_now BTC 0.25</code> — short 0.25 BTC perp now "
             "(negative size = long)")
    if len(context.args or []) != 2:
        await _reply(update, usage)
        return
    asset = context.args[0].upper()
    try:
        size = float(context.args[1])
        if size == 0:
            raise ValueError
    except ValueError:
        await _reply(update, usage)
        return

    msg = await update.effective_message.reply_text(
        f"⏳ Routing {abs(size):g} {asset} perp hedge across venues…")
    side = "sell" if size > 0 else "buy"
    symbol = f"{asset}/USDT:USDT"
    try:
        plan = await app.engine.router.route(symbol, side, abs(size))
        if plan is None:
            raise RuntimeError("no venue returned an order book")
    except Exception as err:  # noqa: BLE001
        await msg.edit_text(f"❌ Could not route the hedge: {err}")
        return

    from ..hedging.strategies import HedgeOrder  # local to avoid cycle at import
    order = HedgeOrder(
        instrument=symbol, kind="perp",
        side="short" if size > 0 else "long", size=abs(size),
        est_price=plan.cost.vwap, venue=plan.venues, cost=plan.cost,
        meta={"allocations": [
            {"venue": a.venue, "size": a.size, "vwap": a.vwap}
            for a in plan.allocations
        ]},
    )
    position = await app.engine.execute_hedge(order, strategy="manual")
    c = plan.cost
    await msg.edit_text(
        f"✅ <b>Manual hedge executed (paper)</b>\n\n"
        f"{position.side} {position.size:g} <b>{position.symbol}</b> "
        f"@ {fmt.usd(position.entry_price)}\n"
        f"Routed via: {plan.venues}\n"
        f"Est. cost: slippage {fmt.usd(c.slippage_usd)} ({c.slippage_bps:.1f} bps) "
        f"+ fees {fmt.usd(c.fee_usd)} = <b>{fmt.usd(c.total_cost_usd)}</b>\n\n"
        f"Check /hedge_status {asset} or /portfolio for the updated book.",
        parse_mode=ParseMode.HTML,
    )


async def cmd_hedge_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/hedge_status ASSET — live hedge book, P&L and coverage."""
    app = _ctx(context)
    if not context.args:
        await _reply(update, "Usage: <code>/hedge_status ASSET</code>, "
                             "e.g. <code>/hedge_status BTC</code>")
        return
    asset = context.args[0].upper()
    msg = await update.effective_message.reply_text("⏳ Computing hedge status…")
    report = await app.engine.snapshot()
    if asset not in report.assets:
        await msg.edit_text(f"No tracked positions in {asset}.")
        return
    status = app.engine.hedge_status(asset, report)
    await msg.edit_text(fmt.fmt_hedge_status(asset, status),
                        parse_mode=ParseMode.HTML)


async def cmd_hedge_history(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/hedge_history [ASSET] [TIMEFRAME] — past executions and cost analysis."""
    app = _ctx(context)
    args = context.args or []
    asset = args[0].upper() if args else None
    try:
        since, label = _parse_window(args[1] if len(args) > 1 else "7d")
    except ValueError as err:
        await _reply(update, f"❌ {err} — e.g. <code>/hedge_history BTC 7d</code>")
        return
    summary = app.journal.summary(asset, since)
    await _reply(update, fmt.fmt_hedge_history(asset, label, summary))


async def cmd_pnl(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/pnl — real-time P&L attribution."""
    app = _ctx(context)
    msg = await update.effective_message.reply_text("⏳ Attributing P&L…")
    report = await app.engine.snapshot()
    breakdowns = app.engine.pnl_attribution(report)
    total = attribution.totals(breakdowns)
    await msg.edit_text(fmt.fmt_pnl(breakdowns, total), parse_mode=ParseMode.HTML)


async def cmd_stress(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/stress — portfolio P&L under standard market shock scenarios."""
    app = _ctx(context)
    msg = await update.effective_message.reply_text("⏳ Running stress scenarios…")
    report = await app.engine.snapshot()
    if not report.assets:
        await msg.edit_text("Empty portfolio — nothing to stress.")
        return
    results = app.engine.stress_test(report)
    await msg.edit_text(fmt.fmt_stress(results), parse_mode=ParseMode.HTML)


async def cmd_chart(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/chart price|var|corr|pnl|stress [ASSET] — visual analytics as images."""
    app = _ctx(context)
    usage = ("Usage: <code>/chart price|var|corr|pnl|stress [ASSET]</code>\n"
             "e.g. <code>/chart price BTC</code> or <code>/chart stress</code>")
    args = context.args or []
    if not args or args[0].lower() not in ("price", "var", "corr", "pnl", "stress"):
        await _reply(update, usage)
        return
    kind = args[0].lower()
    asset = (args[1].upper() if len(args) > 1 else "BTC")
    msg = await update.effective_message.reply_text("⏳ Rendering chart…")

    try:
        if kind == "price":
            closes = await app.exchanges.get_close_series(f"{asset}/USDT")
            image = charts.price_chart(asset, closes)
            caption = f"{asset}/USDT price — last {len(closes)} hourly candles"
        elif kind == "var":
            closes = await app.exchanges.get_close_series(f"{asset}/USDT")
            returns = log_returns(closes)
            var_pct = float(-np.percentile(returns, 5)) * 100
            image = charts.var_histogram(f"{asset}/USDT", returns, var_pct)
            caption = f"{asset} hourly return distribution vs 95% VaR"
        else:
            report = await app.engine.snapshot()
            if not report.assets:
                await msg.edit_text("Empty portfolio — nothing to chart.")
                return
            if kind == "corr":
                if report.correlations is None:
                    await msg.edit_text("Need at least two assets for correlations.")
                    return
                image = charts.correlation_heatmap(report.correlations)
                caption = "Cross-asset return correlations"
            elif kind == "pnl":
                breakdowns = app.engine.pnl_attribution(report)
                image = charts.pnl_attribution_chart(breakdowns)
                caption = "P&L attribution by asset (◆ = net)"
            else:  # stress
                results = app.engine.stress_test(report)
                image = charts.stress_chart(results)
                caption = "Stress test — portfolio P&L by scenario"
        await update.effective_message.reply_photo(image, caption=caption)
        await msg.delete()
    except Exception as err:  # noqa: BLE001
        logger.exception("Chart generation failed")
        await msg.edit_text(f"❌ Chart failed: {err}")


async def cmd_summary(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/summary now|off|HOURS — periodic risk summaries."""
    app = _ctx(context)
    arg = (context.args[0].lower() if context.args else "now")
    if arg == "now":
        await cmd_portfolio(update, context)
    elif arg == "off":
        app.engine.thresholds.update(summary_interval_hours=0.0)
        await _reply(update, "🔕 Periodic risk summaries disabled.")
    else:
        try:
            hours = float(arg)
            if hours <= 0:
                raise ValueError
        except ValueError:
            await _reply(update, "Usage: <code>/summary now|off|HOURS</code>, "
                                 "e.g. <code>/summary 6</code>")
            return
        app.engine.thresholds.update(summary_interval_hours=hours)
        await _reply(update, f"🔔 Periodic risk summary every <b>{hours:g}h</b> "
                             f"to all subscribers.")


async def cmd_alert(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/alert ASSET price|delta|var >|< VALUE — custom one-shot risk alerts."""
    app = _ctx(context)
    try:
        alert = parse_alert(update.effective_chat.id, context.args or [])
    except (ValueError, IndexError) as err:
        await _reply(update,
                     f"❌ {err}\n\nExamples:\n"
                     "<code>/alert BTC price &gt; 65000</code>\n"
                     "<code>/alert ETH delta &gt; 12000</code>\n"
                     "<code>/alert PORTFOLIO var &gt; 4</code>")
        return
    app.alert_store.add(alert)
    await _reply(update, f"🔔 Alert set: <b>{alert.describe()}</b>\n"
                         "You will be notified once when it triggers "
                         "(checked every monitor cycle).")


async def cmd_alerts(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/alerts — list and remove custom alerts."""
    app = _ctx(context)
    alerts = app.alert_store.for_chat(update.effective_chat.id)
    await _reply(update, fmt.fmt_alerts(alerts), kb.alerts_keyboard(alerts))


# -- bonus: ML, portfolio hedging, advanced strategies, backtest, compliance ----

async def cmd_forecast(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/forecast [ASSET] — ML vol forecasts + optimal hedge timing signal."""
    app = _ctx(context)
    asset = (context.args[0].upper() if context.args else "BTC")
    msg = await update.effective_message.reply_text(
        f"⏳ Fitting vol models for {asset} (EWMA / GARCH / ridge)…")
    try:
        data = await app.engine.forecast_asset(asset)
    except Exception as err:  # noqa: BLE001
        await msg.edit_text(f"❌ Forecast failed for {asset}: {err}")
        return
    await msg.edit_text(fmt.fmt_forecast(asset, data), parse_mode=ParseMode.HTML)


async def cmd_hedge_portfolio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/hedge_portfolio — one beta-sized perp hedge program across every
    exposed asset, with portfolio VaR before/after."""
    app = _ctx(context)
    msg = await update.effective_message.reply_text(
        "⏳ Building multi-asset hedge program…")
    report = await app.engine.snapshot()
    if not report.assets:
        await msg.edit_text("Empty portfolio — nothing to hedge.")
        return
    proposals, var_before, var_after = await app.engine.propose_portfolio_hedge(report)
    text = fmt.fmt_portfolio_hedge(proposals, var_before, var_after)
    keyboard = None
    if proposals:
        entries = stash_proposals(app, proposals)
        keyboard = kb.hedge_proposal_keyboard(entries)
    await msg.edit_text(text, parse_mode=ParseMode.HTML, reply_markup=keyboard)


ADVANCED_STRATEGIES = ("straddle", "butterfly", "iron_condor")


async def cmd_strategy(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/strategy ASSET straddle|butterfly|iron_condor [CONTRACTS] — advanced
    multi-leg option structures from the live Deribit chain."""
    from ..hedging.strategies import build_butterfly, build_iron_condor, build_straddle

    app = _ctx(context)
    usage = ("Usage: <code>/strategy ASSET straddle|butterfly|iron_condor "
             "[CONTRACTS]</code>\ne.g. <code>/strategy BTC iron_condor 0.5</code>")
    args = context.args or []
    if len(args) < 2 or args[1].lower() not in ADVANCED_STRATEGIES:
        await _reply(update, usage)
        return
    asset, name = args[0].upper(), args[1].lower()
    try:
        contracts = float(args[2]) if len(args) > 2 else max(
            round(app.portfolio.spot_delta_units(asset), 2), 0.1)
        if contracts <= 0:
            raise ValueError
    except ValueError:
        await _reply(update, usage)
        return

    msg = await update.effective_message.reply_text(
        f"⏳ Building {name.replace('_', ' ')} from the {asset} option chain…")
    try:
        chain = await app.exchanges.get_option_chain(asset)
    except Exception as err:  # noqa: BLE001
        await msg.edit_text(f"❌ Deribit chain fetch failed: {err}")
        return

    if name == "straddle":
        proposal = build_straddle(asset, contracts, chain["puts"], chain["calls"])
    elif name == "butterfly":
        proposal = build_butterfly(asset, contracts, chain["calls"])
    else:
        proposal = build_iron_condor(asset, contracts, chain["puts"], chain["calls"])

    if proposal is None:
        await msg.edit_text(
            f"Could not build a {name.replace('_', ' ')} for {asset} — the "
            f"chain has too few usable strikes (options exist for BTC/ETH).")
        return
    entries = stash_proposals(app, [proposal])
    await msg.edit_text(
        f"🎯 <b>{proposal.label} — {asset}</b>\n\n" + fmt.fmt_proposal(proposal),
        parse_mode=ParseMode.HTML,
        reply_markup=kb.hedge_proposal_keyboard(entries),
    )


async def cmd_backtest(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/backtest [ASSET] [WINDOW] [THRESHOLD] — validate hedging policies on
    real history: dynamic vs periodic vs static, with an equity-curve chart."""
    from ..backtest.engine import compare_modes

    app = _ctx(context)
    args = context.args or []
    asset = (args[0].upper() if args else "BTC")
    window = args[1] if len(args) > 1 else "14d"
    try:
        since, label = _parse_window(window)
        bars = min(max(int((time.time() - since) / 3600), 48), 720)
        threshold = (float(args[2]) if len(args) > 2
                     else app.engine.thresholds.thresholds.max_delta_usd)
    except ValueError as err:
        await _reply(update, f"❌ {err} — e.g. <code>/backtest BTC 14d 5000</code>")
        return

    msg = await update.effective_message.reply_text(
        f"⏳ Backtesting {asset} hedging policies over {label} ({bars} bars)…")
    try:
        closes = await app.exchanges.get_close_series(f"{asset}/USDT", "1h", bars)
    except Exception as err:  # noqa: BLE001
        await msg.edit_text(f"❌ Could not fetch history: {err}")
        return

    spot_units = app.portfolio.spot_delta_units(asset) or 1.0
    results = compare_modes(closes, spot_units, threshold)
    await msg.edit_text(fmt.fmt_backtest(asset, label, results),
                        parse_mode=ParseMode.HTML)
    best = max(results, key=lambda r: r.variance_reduction)
    image = charts.backtest_chart(asset, best)
    await update.effective_message.reply_photo(
        image, caption=f"{asset} backtest — best policy: {best.config.mode}")


async def cmd_report(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/report — regulatory-style position report (JSON + CSV) with risk
    disclosure, exported to reports/ and sent as documents."""
    from ..compliance.reporting import RISK_DISCLOSURE, build_report, write_files
    from ..config import PROJECT_ROOT

    app = _ctx(context)
    msg = await update.effective_message.reply_text("⏳ Generating position report…")
    report = await app.engine.snapshot()
    data = build_report(report, app.portfolio, app.engine.thresholds.thresholds,
                        app.journal)
    json_path, csv_path = write_files(data, PROJECT_ROOT / "reports")

    pr = data["portfolio_risk"]
    summary = (
        f"📄 <b>Position &amp; risk report generated</b>\n"
        f"<i>{data['generated_utc']} UTC · mode: paper trading</i>\n\n"
        f"Positions: {len(data['positions'])}\n"
        f"Gross notional: {fmt.usd(pr['gross_notional_usd'])}\n"
        f"Net delta: {fmt.usd(pr['net_delta_usd'])}\n"
        f"VaR 95% 1d: {fmt.usd(pr['var_95_1d_parametric_usd'])}\n"
        f"Hedge executions: {data['execution_summary']['hedge_executions']} "
        f"(avg cost {data['execution_summary']['avg_cost_bps']} bps)\n\n"
        f"<i>{RISK_DISCLOSURE[:350]}…</i>"
    )
    await msg.edit_text(summary, parse_mode=ParseMode.HTML)
    with json_path.open("rb") as jf:
        await update.effective_message.reply_document(jf, filename=json_path.name)
    with csv_path.open("rb") as cf:
        await update.effective_message.reply_document(cf, filename=csv_path.name)


async def cmd_effectiveness(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/effectiveness — hedging effectiveness and cost-benefit analysis."""
    app = _ctx(context)
    msg = await update.effective_message.reply_text("⏳ Analysing hedge effectiveness…")
    report = await app.engine.snapshot()
    if not report.assets:
        await msg.edit_text("Empty portfolio — nothing to analyse.")
        return
    eff = app.engine.hedge_effectiveness(report)
    await msg.edit_text(fmt.fmt_effectiveness(eff), parse_mode=ParseMode.HTML)


async def cmd_set_threshold(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    app = _ctx(context)
    usage = ("Usage: <code>/set_threshold delta|var|min_notional|rebalance|"
             "large_trade VALUE</code>\n"
             "e.g. <code>/set_threshold delta 5000</code> or "
             "<code>/set_threshold var 4</code>")
    if len(context.args or []) != 2:
        await _reply(update, usage)
        return
    key_map = {"delta": "max_delta_usd", "var": "max_var_pct",
               "min_notional": "min_hedge_notional",
               "rebalance": "rebalance_band_usd",
               "large_trade": "large_trade_usd"}
    key = key_map.get(context.args[0].lower())
    try:
        value = float(context.args[1])
        if key is None or value <= 0:
            raise ValueError
    except ValueError:
        await _reply(update, usage)
        return
    app.engine.thresholds.update(**{key: value})
    await _reply(update, fmt.fmt_settings(app.engine.thresholds.thresholds,
                                          app.settings.monitor_interval,
                                          app.monitor.running))


# -- execution helpers ----------------------------------------------------------

async def _execute_and_report(edit, app: AppContext, proposal: HedgeProposal,
                              fraction: float = 1.0) -> None:
    positions = await app.engine.execute_proposal(proposal, fraction)
    pct = f" ({fraction:.0%} of proposed size)" if fraction < 1.0 else ""
    lines = [f"✅ <b>Hedge executed (paper){pct}</b>\n"]
    for pos in positions:
        lines.append(f"{pos.side} {pos.size:g} <b>{pos.symbol}</b> "
                     f"@ {fmt.usd(pos.entry_price)} — {pos.exchange}")
    if fraction < 1.0:
        lines.append("\nRun /hedge again to size the remainder with fresh pricing.")
    lines.append("\nCheck the updated exposure with /portfolio.")
    await edit("\n".join(lines), kb.main_menu())


async def _run_twap(application, chat_id: int, message_id: int,
                    proposal: HedgeProposal) -> None:
    """Gradual position adjustment: execute the perp hedge in equal slices to
    minimise market impact, editing the alert message with live progress."""
    app: AppContext = application.bot_data["ctx"]
    order = proposal.orders[0]
    frac = 1.0 / TWAP_SLICES
    fills = []
    try:
        for i in range(TWAP_SLICES):
            pos = await app.engine.execute_hedge(order, frac)
            fills.append(pos)
            done = i + 1 == TWAP_SLICES
            lines = [f"🐢 <b>TWAP execution</b> — slice {i + 1}/{TWAP_SLICES}"
                     + (" ✅ complete" if done else f", next in {TWAP_INTERVAL_S}s")]
            for j, f_ in enumerate(fills, 1):
                lines.append(f"  {j}. {f_.side} {f_.size:g} {f_.symbol} "
                             f"@ {fmt.usd(f_.entry_price)}")
            if done:
                avg = sum(f_.entry_price * f_.size for f_ in fills) / sum(f_.size for f_ in fills)
                lines.append(f"\nAverage fill: <b>{fmt.usd(avg)}</b> · "
                             f"total {sum(f_.size for f_ in fills):g} {proposal.asset}")
                lines.append("Check the updated exposure with /portfolio.")
            await application.bot.edit_message_text(
                "\n".join(lines), chat_id=chat_id, message_id=message_id,
                parse_mode=ParseMode.HTML,
            )
            if not done:
                await asyncio.sleep(TWAP_INTERVAL_S)
    except Exception as err:  # noqa: BLE001
        logger.exception("TWAP execution failed: %s", err)
        try:
            await application.bot.send_message(
                chat_id, f"❌ TWAP execution stopped after {len(fills)} slices: {err}")
        except Exception:  # noqa: BLE001
            pass


# -- callbacks ------------------------------------------------------------------

async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    app = _ctx(context)
    query = update.callback_query
    data = query.data or ""
    await query.answer()

    async def edit(text: str, keyboard=None) -> None:
        try:
            await query.edit_message_text(text, parse_mode=ParseMode.HTML,
                                          reply_markup=keyboard)
        except BadRequest as err:
            if "not modified" not in str(err).lower():
                raise

    thresholds = app.engine.thresholds

    if data == "menu:main":
        await edit(fmt.WELCOME, kb.main_menu())
    elif data == "menu:help":
        await edit(fmt.HELP, kb.main_menu())
    elif data in ("menu:portfolio", "menu:risk", "dash:refresh", "view:analytics"):
        await edit("⏳ Computing live risk snapshot…")
        report = await app.engine.snapshot()
        await edit(fmt.fmt_report(report, thresholds.thresholds),
                   kb.back_and_refresh("dash:refresh"))
    elif data == "menu:positions":
        positions = app.portfolio.all()
        await edit(fmt.fmt_positions(positions), kb.positions_keyboard(positions))
    elif data == "menu:settings":
        await edit(fmt.fmt_settings(thresholds.thresholds,
                                    app.settings.monitor_interval,
                                    app.monitor.running),
                   kb.settings_keyboard(thresholds.thresholds))
    elif data in ("set:auto", "set:dyn", "set:mon"):
        key = {"set:auto": "auto_hedge", "set:dyn": "dynamic_rebalance",
               "set:mon": "monitoring_enabled"}[data]
        thresholds.update(**{key: not getattr(thresholds.thresholds, key)})
        if key == "monitoring_enabled" and thresholds.thresholds.monitoring_enabled:
            app.monitor.start()
        await edit(fmt.fmt_settings(thresholds.thresholds,
                                    app.settings.monitor_interval,
                                    app.monitor.running),
                   kb.settings_keyboard(thresholds.thresholds))
    elif data == "adj":
        t = thresholds.thresholds
        await edit(
            f"🎚 <b>Adjust thresholds</b>\n\n"
            f"Current: Δ limit {fmt.usd(t.max_delta_usd)} · "
            f"VaR limit {t.max_var_pct:.2f}%\n"
            f"Pick an adjustment (or use <code>/set_threshold</code> for exact "
            f"values):",
            kb.adjust_threshold_keyboard(),
        )
    elif data.startswith("adj:"):
        _, which, factor = data.split(":")
        factor = float(factor)
        t = thresholds.thresholds
        if which == "delta":
            thresholds.update(max_delta_usd=round(t.max_delta_usd * factor, 2))
        else:
            thresholds.update(max_var_pct=round(t.max_var_pct * factor, 2))
        t = thresholds.thresholds
        await edit(
            f"✅ Updated: Δ limit {fmt.usd(t.max_delta_usd)} · "
            f"VaR limit {t.max_var_pct:.2f}%",
            kb.adjust_threshold_keyboard(),
        )
    elif data.startswith("rm:"):
        pos = app.portfolio.remove(data[3:])
        positions = app.portfolio.all()
        note = f"🗑 Closed {pos.side} {pos.size:g} {pos.symbol}.\n\n" if pos else ""
        await edit(note + fmt.fmt_positions(positions), kb.positions_keyboard(positions))
    elif data.startswith("al_rm:"):
        app.alert_store.remove(data[6:])
        alerts = app.alert_store.for_chat(query.message.chat_id)
        await edit(fmt.fmt_alerts(alerts), kb.alerts_keyboard(alerts))
    elif data.startswith(("hx:", "hx50:")):
        fraction = 0.5 if data.startswith("hx50:") else 1.0
        token = data.split(":", 1)[1]
        proposal = app.pending_proposals.pop(token, None)
        if proposal is None:
            await edit("⚠️ This hedge proposal expired. Run /hedge again for fresh pricing.")
            return
        await _execute_and_report(edit, app, proposal, fraction)
    elif data.startswith("twap:"):
        proposal = app.pending_proposals.pop(data[5:], None)
        if proposal is None:
            await edit("⚠️ This hedge proposal expired. Run /hedge again for fresh pricing.")
            return
        await edit(f"🐢 <b>TWAP execution started</b> — {TWAP_SLICES} slices every "
                   f"{TWAP_INTERVAL_S}s…")
        task = asyncio.create_task(_run_twap(
            context.application, query.message.chat_id, query.message.message_id,
            proposal,
        ))
        app.background_tasks.add(task)
        task.add_done_callback(app.background_tasks.discard)
    elif data.startswith("mute:"):
        seconds = int(data[5:])
        app.monitor.mute(seconds)
        await edit(f"🔕 Breach alerts muted for {seconds // 60} minutes.")
    elif data == "dismiss":
        await edit("✖️ Dismissed. I will alert you again on the next monitor cycle "
                   "if the breach persists.")
