"""HTML message formatting for Telegram."""

from __future__ import annotations

import time
from typing import List

from ..hedging.engine import AlertEvent, RiskReport
from ..hedging.strategies import HedgeProposal
from ..portfolio.models import Portfolio, Position
from ..risk.thresholds import RiskThresholds


def usd(x: float) -> str:
    return f"${x:,.2f}"


def _stamp(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(ts))


WELCOME = (
    "🛡 <b>Spot Exposure Hedging Bot</b>\n\n"
    "I monitor the directional risk of your spot positions and hedge it with "
    "perpetual futures or options (OKX · Bybit · Deribit market data, "
    "smart-routed, paper-traded execution).\n\n"
    "<b>Quick start</b>\n"
    "1. <code>/monitor_risk BTC 0.5 5000</code> — monitor 0.5 BTC, alert when "
    "net delta &gt; $5,000\n"
    "2. <code>/portfolio</code> — live risk dashboard\n"
    "3. <code>/hedge BTC</code> — compare hedging strategies with costs\n"
    "4. <code>/auto_hedge on</code> — hedge breaches automatically\n\n"
    "Use the buttons below or /help for all commands."
)

HELP = (
    "<b>Monitoring service</b>\n"
    "<code>/monitor_risk ASSET SIZE THRESHOLD</code> — start monitoring a spot "
    "position with a per-asset delta limit (e.g. <code>/monitor_risk BTC 0.5 5000</code>)\n"
    "<code>/monitoring on|off|status</code> — start/stop/inspect the service\n\n"
    "<b>Positions &amp; analytics</b>\n"
    "<code>/add SYMBOL SIZE [PRICE]</code> — track a spot position (negative = short)\n"
    "<code>/positions</code> — list &amp; close positions\n"
    "<code>/portfolio</code>, <code>/risk</code> — live dashboard (VaR, drawdown, "
    "correlations, Greeks)\n"
    "<code>/options ASSET</code> — Deribit ATM put chain with Greeks\n\n"
    "<b>Hedging</b>\n"
    "<code>/hedge ASSET [STRATEGY]</code> — propose hedges now; strategy = "
    "<code>perp</code>, <code>put</code>, <code>call</code>, <code>collar</code> "
    "or <code>all</code>\n"
    "<code>/hedge_now ASSET SIZE</code> — hedge SIZE units immediately "
    "(positive = short perp)\n"
    "<code>/hedge_status ASSET</code> — live hedge book, P&amp;L and coverage\n"
    "<code>/hedge_history [ASSET] [TIMEFRAME]</code> — past executions &amp; costs "
    "(e.g. <code>/hedge_history BTC 7d</code>)\n"
    "<code>/auto_hedge on|off|STRATEGY THRESHOLD</code> — configure automated "
    "hedging (e.g. <code>/auto_hedge perp 5000</code>)\n"
    "<code>/set_threshold delta|var|min_notional|rebalance|large_trade VALUE</code>\n\n"
    "<b>Analytics</b>\n"
    "<code>/pnl</code> — real-time P&amp;L attribution (spot vs hedges vs costs)\n"
    "<code>/stress</code> — stress test under market shock scenarios\n"
    "<code>/chart price|var|corr|pnl|stress [ASSET]</code> — visual analytics\n"
    "<code>/summary now|off|HOURS</code> — periodic risk summaries\n"
    "<code>/alert ASSET price|delta|var &gt;|&lt; VALUE</code> — custom alerts "
    "(<code>/alerts</code> to manage)\n\n"
    "<b>Advanced (bonus)</b>\n"
    "<code>/forecast BTC</code> — ML vol forecast + hedge timing signal\n"
    "<code>/hedge_portfolio</code> — multi-asset hedge program with VaR impact\n"
    "<code>/strategy BTC straddle|butterfly|iron_condor [N]</code> — multi-leg "
    "option structures\n"
    "<code>/backtest BTC 14d [THRESHOLD]</code> — validate hedging policies "
    "on real history\n"
    "<code>/effectiveness</code> — hedge effectiveness &amp; cost-benefit\n"
    "<code>/report</code> — regulatory position report (JSON/CSV + disclosure)\n\n"
    "<b>Examples</b>\n"
    "<code>/monitor_risk ETH 10 8000</code> · <code>/hedge BTC collar</code> · "
    "<code>/alert BTC price &gt; 65000</code> · <code>/backtest BTC 30d</code>"
)


def fmt_positions(positions: List[Position]) -> str:
    if not positions:
        return ("📋 <b>Positions</b>\n\nNo positions yet. Start with "
                "<code>/monitor_risk BTC 0.5 5000</code> or <code>/add BTC 0.5</code>.")
    lines = ["📋 <b>Positions</b>\n"]
    kind_icon = {"spot": "🪙", "perp_hedge": "🔁", "option_hedge": "🛡"}
    for p in positions:
        lines.append(
            f"{kind_icon.get(p.kind, '•')} <b>{p.symbol}</b> — {p.side} "
            f"{p.size:g} @ {usd(p.entry_price)}  <i>({p.kind}, {p.exchange})</i>"
        )
    return "\n".join(lines)


def fmt_report(report: RiskReport, thresholds: RiskThresholds) -> str:
    if not report.assets:
        return (
            "📊 <b>Portfolio</b>\n\nEmpty portfolio — start with "
            "<code>/monitor_risk BTC 0.5 5000</code> to begin monitoring."
        )
    lines = [f"📊 <b>Portfolio Risk Dashboard</b>\n<i>{_stamp(report.timestamp)}</i>\n"]
    for a, r in report.assets.items():
        limit = thresholds.delta_limit(a)
        icon = "⚠️" if abs(r.net_delta_usd) > limit else "✅"
        lines.append(
            f"{icon} <b>{a}</b>  spot {usd(r.spot_price)}\n"
            f"    spot {r.spot_units:+.4f} · perp {r.perp_hedge_units:+.4f} · "
            f"opt Δ {r.option_delta_units:+.4f}\n"
            f"    <b>net Δ {r.net_delta_units:+.4f} ({usd(r.net_delta_usd)})</b> "
            f"— limit {usd(limit)}\n"
            f"    hedge β {r.hedge_ratio.beta:.3f} · corr {r.hedge_ratio.correlation:.3f}"
        )
        if r.option_gamma or r.option_vega:
            lines.append(
                f"    Γ {r.option_gamma:+.6f} · Θ {usd(r.option_theta)}/day · "
                f"ν {usd(r.option_vega)}/vol pt"
            )
    lines.append(
        f"\n<b>Portfolio</b>\n"
        f"Gross notional: {usd(report.portfolio_value)}\n"
        f"Net delta: {usd(report.total_net_delta_usd)}\n"
        f"Greeks: Γ {report.total_gamma:+.6f} · Θ {usd(report.total_theta_usd)}/day · "
        f"ν {usd(report.total_vega_usd)}/vol pt\n"
        f"VaR 95% 1d: {usd(report.var_parametric)} ({report.var_pct:.2f}%, "
        f"limit {thresholds.max_var_pct:.1f}%)\n"
        f"VaR (historical): {usd(report.var_historical)}\n"
        f"Max drawdown (lookback window): {report.max_drawdown:.2%}"
    )
    if report.correlations is not None:
        lines.append("\n<b>Correlations</b>")
        syms = list(report.correlations.columns)
        for i, s1 in enumerate(syms):
            for s2 in syms[i + 1:]:
                lines.append(f"  {s1}/{s2}: {report.correlations.loc[s1, s2]:.3f}")
    if report.breaches:
        lines.append("\n🚨 <b>Active breaches</b>")
        lines.extend(f"  • {b.message}" for b in report.breaches)
    return "\n".join(lines)


def fmt_proposal(p: HedgeProposal) -> str:
    """One hedge proposal with legs, routing and full cost breakdown."""
    lines = [f"▸ <b>{p.label}</b>"]
    for o in p.orders:
        lines.append(f"   {o.side.upper()} {o.size:g} <b>{o.instrument}</b> "
                     f"@ ~{usd(o.est_price)}")
        allocs = o.meta.get("allocations") or []
        if len(allocs) > 1:
            route = " + ".join(f"{a['venue']} {a['size']:.4f}" for a in allocs)
            lines.append(f"   route: {route}")
        elif o.venue:
            lines.append(f"   venue: {o.venue}")
        if o.cost:
            c = o.cost
            lines.append(
                f"   est cost: slippage {usd(c.slippage_usd)} "
                f"({c.slippage_bps:.1f} bps) + fees {usd(c.fee_usd)} "
                f"= <b>{usd(c.total_cost_usd)}</b>"
            )
    lines.append(f"   Δ impact: {p.delta_impact:+.4f} {p.asset}")
    lines.append(f"   <i>{p.rationale}</i>")
    return "\n".join(lines)


def _asset_detail(report: RiskReport, asset: str, portfolio: Portfolio,
                  thresholds: RiskThresholds) -> str:
    r = report.assets[asset]
    pos_bits = []
    for p in portfolio.all():
        if p.base_asset == asset:
            pos_bits.append(f"{p.side} {p.size:g} {p.symbol} ({p.kind})")
    return (
        f"<b>{asset}</b> — spot {usd(r.spot_price)}\n"
        f"  positions: {'; '.join(pos_bits) if pos_bits else 'none'}\n"
        f"  net delta: <b>{r.net_delta_units:+.4f} {asset} "
        f"({usd(r.net_delta_usd)})</b> · limit {usd(thresholds.delta_limit(asset))}\n"
        f"  hedge β {r.hedge_ratio.beta:.3f} · spot/perp corr "
        f"{r.hedge_ratio.correlation:.3f}"
    )


def fmt_alert(event: AlertEvent, thresholds: RiskThresholds,
              portfolio: Portfolio) -> str:
    """Breach / rebalance alert: positions, risk metrics, recommended hedges
    with sizes and estimated costs."""
    report = event.report
    if event.kind == "breach":
        lines = [f"🚨 <b>Risk threshold breached</b>\n<i>{_stamp(report.timestamp)}</i>\n"]
        lines.extend(f"• {b.message}" for b in report.breaches)
    else:
        lines = [f"🔁 <b>Dynamic hedge rebalance</b>\n<i>{_stamp(report.timestamp)}</i>\n",
                 "Residual delta drifted outside the rebalance band."]

    involved = {p.asset for p in event.executed + event.proposed}
    involved.update(b.asset for b in report.breaches
                    if b.metric == "delta" and event.kind == "breach")
    if involved:
        lines.append("")
        for asset in sorted(involved):
            if asset in report.assets:
                lines.append(_asset_detail(report, asset, portfolio, thresholds))

    lines.append(
        f"\n<b>Portfolio risk</b>: VaR 95% 1d {usd(report.var_parametric)} "
        f"({report.var_pct:.2f}%) · max DD {report.max_drawdown:.2%}"
    )

    if event.executed:
        lines.append("\n🤖 <b>Auto-executed</b> (paper):")
        for p in event.executed:
            lines.append(fmt_proposal(p))
    if event.proposed:
        header = ("\n<b>Recommended hedges</b> — confirm to execute (paper):"
                  if not event.auto else
                  "\n<b>Requires confirmation</b> (large trade or options strategy):")
        lines.append(header)
        for p in event.proposed:
            lines.append("")
            lines.append(fmt_proposal(p))
    if not event.executed and not event.proposed:
        lines.append("\nNo hedge above the minimum notional could be constructed.")
    return "\n".join(lines)


def fmt_option_chain(asset: str, quotes) -> str:
    if not quotes:
        return f"No Deribit options found for {asset} (options are listed for BTC/ETH)."
    lines = [f"🛡 <b>{asset} ATM puts (Deribit)</b>\n"]
    for q in quotes:
        days = q.t_years * 365
        lines.append(
            f"<b>{q.instrument}</b>\n"
            f"  strike {usd(q.strike)} · {days:.0f}d · mark {usd(q.mark_price_usd)} · "
            f"IV {q.mark_iv:.0%}\n"
            f"  Δ {q.delta:+.3f} · Γ {q.gamma:.6f} · Θ {q.theta:+.2f} · ν {q.vega:.2f}"
        )
    return "\n".join(lines)


def fmt_settings(thresholds: RiskThresholds, interval: int,
                 monitor_running: bool) -> str:
    per_asset = "\n".join(
        f"    {a}: {usd(v)}" for a, v in sorted(thresholds.asset_delta_limits.items())
    ) or "    (none — global limit applies)"
    return (
        "⚙️ <b>Settings</b>\n\n"
        f"Monitoring service: "
        f"{'🟢 running' if monitor_running and thresholds.monitoring_enabled else '🔴 stopped'} "
        f"(every {interval}s)\n"
        f"Auto-hedge: {'🟢 ON' if thresholds.auto_hedge else '🔴 OFF'}\n"
        f"Dynamic rebalance: {'🟢 ON' if thresholds.dynamic_rebalance else '🔴 OFF'} "
        f"(band {usd(thresholds.rebalance_band_usd)})\n\n"
        f"Global Δ limit: {usd(thresholds.max_delta_usd)}\n"
        f"Per-asset Δ limits:\n{per_asset}\n"
        f"Max VaR: {thresholds.max_var_pct:.2f}% of gross notional\n"
        f"Min hedge notional: {usd(thresholds.min_hedge_notional)}\n"
        f"Large-trade confirmation above: {usd(thresholds.large_trade_usd)}\n\n"
        "Change with <code>/set_threshold delta|var|min_notional|rebalance|"
        "large_trade VALUE</code>, <code>/monitor_risk</code>, "
        "<code>/monitoring on|off</code>."
    )


def fmt_hedge_status(asset: str, status: dict) -> str:
    """Current hedge book, unrealised P&L and coverage for one asset."""
    risk = status["risk"]
    lines = [f"🛡 <b>{asset} hedge status</b>\n",
             f"Spot exposure: {risk.spot_units:+.4f} {asset} "
             f"({usd(risk.spot_units * risk.spot_price)})",
             f"Net delta after hedges: <b>{risk.net_delta_units:+.4f} "
             f"({usd(risk.net_delta_usd)})</b>",
             f"Hedge coverage: <b>{status['coverage_pct']:.1f}%</b>"]
    if status["hedges"]:
        lines.append("\n<b>Open hedges</b>")
        total_pnl = 0.0
        for h in status["hedges"]:
            p = h["position"]
            total_pnl += h["pnl"]
            icon = "🟢" if h["pnl"] >= 0 else "🔴"
            lines.append(
                f"{icon} {p.side} {p.size:g} <b>{p.symbol}</b>\n"
                f"    entry {usd(p.entry_price)} → now {usd(h['current_price'])} · "
                f"P&amp;L <b>{usd(h['pnl'])}</b>"
            )
        lines.append(f"\nHedge P&amp;L (unrealised): <b>{usd(total_pnl)}</b>")
    else:
        lines.append("\nNo open hedges. Use /hedge or /hedge_now to open one.")
    j = status.get("journal")
    if j and j.count:
        lines.append(f"Lifetime executions: {j.count} · costs paid "
                     f"{usd(j.total_cost)} ({j.avg_cost_bps:.1f} bps avg)")
    return "\n".join(lines)


def fmt_hedge_history(asset: str | None, window_label: str, summary) -> str:
    """Historical hedging executions and cost analysis."""
    scope = asset or "all assets"
    if not summary.count:
        return (f"📜 <b>Hedge history — {scope}, {window_label}</b>\n\n"
                "No hedge executions in this window.")
    lines = [f"📜 <b>Hedge history — {scope}, {window_label}</b>\n"]
    for r in summary.records[-15:]:
        when = time.strftime("%m-%d %H:%M", time.gmtime(r.ts))
        lines.append(
            f"• <i>{when}</i> [{r.strategy}] {r.side} {r.size:g} "
            f"<b>{r.instrument}</b> @ {usd(r.fill_price)} via {r.venue} · "
            f"cost {usd(r.cost_usd)}"
        )
    if summary.count > 15:
        lines.append(f"  …and {summary.count - 15} earlier executions")
    lines.append(
        f"\n<b>Totals</b>: {summary.count} executions · notional "
        f"{usd(summary.total_notional)}\n"
        f"Costs: slippage {usd(summary.total_slippage)} + fees "
        f"{usd(summary.total_fees)} = <b>{usd(summary.total_cost)}</b> "
        f"({summary.avg_cost_bps:.1f} bps of notional)"
    )
    return "\n".join(lines)


def fmt_pnl(breakdowns: dict, total) -> str:
    """Real-time P&L attribution report."""
    if not breakdowns:
        return "💰 <b>P&amp;L attribution</b>\n\nNo positions to attribute."
    lines = ["💰 <b>P&amp;L attribution</b> (vs entry prices)\n"]
    for asset in sorted(breakdowns):
        b = breakdowns[asset]
        icon = "🟢" if b.net_pnl >= 0 else "🔴"
        lines.append(
            f"{icon} <b>{asset}</b>\n"
            f"    spot {usd(b.spot_pnl)} · perp hedge {usd(b.perp_pnl)} · "
            f"options {usd(b.option_pnl)}\n"
            f"    hedge costs −{usd(b.hedge_costs)} → hedge net "
            f"{usd(b.hedge_pnl)}\n"
            f"    <b>net P&amp;L {usd(b.net_pnl)}</b>"
        )
    lines.append(
        f"\n<b>TOTAL</b>: spot {usd(total.spot_pnl)} + hedges "
        f"{usd(total.hedge_pnl)} = <b>{usd(total.net_pnl)}</b>"
    )
    return "\n".join(lines)


def fmt_stress(results: list) -> str:
    """Stress test table."""
    lines = ["🌪 <b>Stress test</b> — portfolio P&amp;L under shocks\n"
             "<i>(options fully repriced: gamma/vega effects included)</i>\n"]
    for r in results:
        icon = "🟢" if r.pnl_usd >= 0 else "🔴"
        lines.append(f"{icon} {r.scenario.name}: <b>{usd(r.pnl_usd)}</b> "
                     f"({r.pnl_pct:+.2f}%)")
    worst = min(results, key=lambda r: r.pnl_usd)
    lines.append(f"\nWorst case: <b>{worst.scenario.name}</b> → "
                 f"{usd(worst.pnl_usd)}")
    return "\n".join(lines)


def fmt_alerts(alerts: list) -> str:
    if not alerts:
        return ("🔔 <b>Custom alerts</b>\n\nNone set. Create one with e.g.\n"
                "<code>/alert BTC price &gt; 65000</code>\n"
                "<code>/alert ETH delta &gt; 12000</code>\n"
                "<code>/alert PORTFOLIO var &gt; 4</code>")
    lines = ["🔔 <b>Custom alerts</b> (one-shot)\n"]
    lines.extend(f"• {a.describe()}" for a in alerts)
    lines.append("\nRemove with the buttons below.")
    return "\n".join(lines)


def fmt_forecast(asset: str, data: dict) -> str:
    """ML volatility forecasts + hedge timing recommendation."""
    lines = [f"🤖 <b>{asset} volatility forecast (ML)</b>\n"
             f"Spot: {usd(data['spot'])} · realized vol (24h): "
             f"{data['realized_annual']:.1%} annualised\n"]
    lines.append("<b>Next-24h forecasts (annualised)</b>")
    for key in ("ewma", "garch", "ml", "ensemble"):
        f = data["forecasts"].get(key)
        if f:
            marker = "★" if key == "ensemble" else "•"
            lines.append(f"  {marker} {f.method}: <b>{f.sigma_annual:.1%}</b>")
    if data.get("implied"):
        lines.append(f"  • Deribit ATM implied: {data['implied']:.1%}")

    s = data["signal"]
    icon = {"hedge_now": "🚨", "neutral": "⚖️", "can_wait": "🕐"}[s.action]
    label = {"hedge_now": "HEDGE NOW", "neutral": "NEUTRAL",
             "can_wait": "CAN WAIT"}[s.action]
    lines.append(f"\n{icon} <b>Timing signal: {label}</b> "
                 f"(forecast/realized = {s.vol_ratio:.2f})\n<i>{s.rationale}</i>")
    if s.instrument_hint:
        lines.append(f"\n💡 {s.instrument_hint}")
    return "\n".join(lines)


def fmt_portfolio_hedge(proposals: list, var_before: float,
                        var_after: float) -> str:
    """Multi-asset portfolio hedge program with VaR impact."""
    if not proposals:
        return ("🧺 <b>Portfolio hedge</b>\n\nNo asset carries enough residual "
                "delta to hedge — the book is already near-neutral.")
    lines = ["🧺 <b>Portfolio hedge program</b> — all assets at once\n"]
    for p in proposals:
        lines.append(fmt_proposal(p))
        lines.append("")
    reduction = (1 - var_after / var_before) * 100 if var_before > 0 else 0.0
    lines.append(f"<b>Portfolio VaR impact (95% 1d)</b>\n"
                 f"Before: {usd(var_before)} → after: {usd(var_after)} "
                 f"(−{reduction:.1f}%)")
    total_cost = sum(p.est_cost_usd for p in proposals)
    lines.append(f"Total est. execution cost: {usd(total_cost)}")
    return "\n".join(lines)


def fmt_backtest(asset: str, window_label: str, results: list) -> str:
    """Backtest comparison across hedging policies."""
    lines = [f"⏮ <b>{asset} hedging backtest</b> — {window_label}, hourly bars\n"]
    mode_names = {"threshold": "Dynamic (threshold band)",
                  "periodic": "Periodic (every 24h)",
                  "static": "Static (hedge once)"}
    for r in results:
        lines.append(
            f"<b>{mode_names.get(r.config.mode, r.config.mode)}</b>\n"
            f"  variance reduction: <b>{r.variance_reduction:.1%}</b>\n"
            f"  P&amp;L: unhedged {usd(r.unhedged_pnl)} → hedged {usd(r.hedged_pnl)}\n"
            f"  max drawdown: {r.max_dd_unhedged:.2%} → {r.max_dd_hedged:.2%}\n"
            f"  costs: {usd(r.total_costs)} ({r.cost_bps_of_notional:.1f} bps) · "
            f"{r.n_rebalances} rebalances"
        )
    best = max(results, key=lambda r: r.variance_reduction - r.cost_bps_of_notional / 1e4)
    lines.append(f"\n🏆 Best risk/cost trade-off: "
                 f"<b>{mode_names.get(best.config.mode)}</b>")
    return "\n".join(lines)


def fmt_effectiveness(report) -> str:
    """Hedging effectiveness & cost-benefit analysis."""
    if report is None:
        return ("📐 <b>Hedge effectiveness</b>\n\nNo market history yet — run "
                "/portfolio first to load a snapshot.")
    lines = ["📐 <b>Hedge effectiveness</b> (current book applied over the "
             "lookback window)\n"]
    lines.append(f"Variance reduction: <b>{report.variance_reduction:.1%}</b>")
    lines.append(f"VaR 95% 1d: {usd(report.var_unhedged_usd)} unhedged → "
                 f"<b>{usd(report.var_hedged_usd)}</b> hedged "
                 f"(−{usd(report.var_reduction_usd)})")
    lines.append(f"Max drawdown: {report.dd_unhedged:.2%} → "
                 f"<b>{report.dd_hedged:.2%}</b>")
    lines.append(f"Exposure: {usd(report.exposure_unhedged)} → "
                 f"{usd(report.exposure_hedged)}")
    lines.append(f"\n<b>Cost-benefit</b>\nHedging costs paid: {usd(report.costs_usd)}")
    if report.costs_usd > 0:
        lines.append(f"Daily VaR removed per $1 of cost: "
                     f"<b>${report.benefit_per_cost:,.2f}</b>")
        verdict = ("✅ Hedging is cost-effective" if report.benefit_per_cost > 1
                   else "⚠️ Costs are high relative to risk removed")
        lines.append(verdict)
    else:
        lines.append("(no hedging costs recorded yet)")
    return "\n".join(lines)


def fmt_monitor_status(thresholds: RiskThresholds, interval: int,
                       monitor_running: bool, report: RiskReport | None) -> str:
    state = ("🟢 <b>running</b>" if monitor_running and thresholds.monitoring_enabled
             else "🔴 <b>stopped</b>")
    lines = [f"🖥 <b>Risk Monitoring Service</b>: {state} (interval {interval}s)\n"]
    if thresholds.asset_delta_limits:
        lines.append("Monitored delta limits:")
        lines.extend(f"  • {a}: {usd(v)}"
                     for a, v in sorted(thresholds.asset_delta_limits.items()))
    else:
        lines.append(f"Global delta limit: {usd(thresholds.max_delta_usd)}")
    lines.append(f"VaR limit: {thresholds.max_var_pct:.2f}%")
    if report and report.assets:
        lines.append("\nLast snapshot:")
        for a, r in report.assets.items():
            lines.append(f"  • {a}: net Δ {usd(r.net_delta_usd)}")
        lines.append(f"  • VaR: {usd(report.var_parametric)} ({report.var_pct:.2f}%)")
    return "\n".join(lines)
