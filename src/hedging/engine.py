"""Risk engine: real-time portfolio risk snapshots, threshold monitoring,
hedge proposal construction (smart-routed, cost-aware) and paper execution."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from ..exchanges.manager import ExchangeManager, perp_symbol
from ..execution.router import SmartOrderRouter
from ..ml import vol_forecast
from ..portfolio.journal import HedgeRecord, TradeJournal
from ..portfolio.models import OPTION_HEDGE, PERP_HEDGE, SPOT, Portfolio, Position
from ..risk import attribution, effectiveness, metrics, stress
from ..risk.alerts import AlertStore
from ..risk.greeks import black_scholes_greeks
from ..risk.thresholds import Breach, ThresholdStore, evaluate
from .strategies import (
    HedgeOrder,
    HedgeProposal,
    build_collar,
    build_covered_call,
    build_perp_proposal,
    build_protective_put,
)

logger = logging.getLogger(__name__)

ALL_STRATEGIES = ("perp", "protective_put", "covered_call", "collar")


@dataclass
class AssetRisk:
    asset: str
    spot_price: float
    perp_price: float
    spot_units: float          # net spot exposure (base units)
    perp_hedge_units: float    # signed perp hedge exposure
    option_delta_units: float  # aggregate option delta in base units
    option_gamma: float
    option_theta: float        # USD per day
    option_vega: float         # USD per vol point
    hedge_ratio: metrics.HedgeRatio

    @property
    def net_delta_units(self) -> float:
        return self.spot_units + self.perp_hedge_units + self.option_delta_units

    @property
    def net_delta_usd(self) -> float:
        return self.net_delta_units * self.spot_price

    @property
    def gross_notional(self) -> float:
        return abs(self.spot_units) * self.spot_price

    @property
    def has_hedges(self) -> bool:
        return self.perp_hedge_units != 0 or self.option_delta_units != 0


@dataclass
class RiskReport:
    timestamp: float
    assets: Dict[str, AssetRisk]
    portfolio_value: float
    var_parametric: float      # 1-day 95% VaR, USD
    var_historical: float
    max_drawdown: float        # fraction over the lookback window
    correlations: Optional[pd.DataFrame]
    breaches: List[Breach] = field(default_factory=list)

    @property
    def total_net_delta_usd(self) -> float:
        return sum(a.net_delta_usd for a in self.assets.values())

    @property
    def var_pct(self) -> float:
        return 100.0 * self.var_parametric / self.portfolio_value if self.portfolio_value else 0.0

    # Portfolio-level Greeks (gamma/theta/vega come from option hedges;
    # delta aggregates spot, perp and option exposure in USD).
    @property
    def total_gamma(self) -> float:
        return sum(a.option_gamma for a in self.assets.values())

    @property
    def total_theta_usd(self) -> float:
        return sum(a.option_theta for a in self.assets.values())

    @property
    def total_vega_usd(self) -> float:
        return sum(a.option_vega for a in self.assets.values())


@dataclass
class AlertEvent:
    """One monitor-cycle alert pushed to Telegram."""
    kind: str                          # "breach" | "rebalance"
    report: RiskReport
    executed: List[HedgeProposal]      # auto-executed this cycle (paper)
    proposed: List[HedgeProposal]      # awaiting user confirmation
    auto: bool


class RiskEngine:
    def __init__(
        self,
        portfolio: Portfolio,
        exchanges: ExchangeManager,
        thresholds: ThresholdStore,
        journal: Optional[TradeJournal] = None,
        risk_free_rate: float = 0.05,
        lookback: int = 200,
        timeframe: str = "1h",
    ):
        self.portfolio = portfolio
        self.exchanges = exchanges
        self.thresholds = thresholds
        self.journal = journal
        self.router = SmartOrderRouter(exchanges)
        self.risk_free_rate = risk_free_rate
        self.lookback = lookback
        self.timeframe = timeframe
        self.last_report: Optional[RiskReport] = None
        self._last_histories: Dict[str, Dict[str, np.ndarray]] = {}

    # -- risk snapshot -------------------------------------------------------

    async def _asset_risk(self, asset: str, history: Dict[str, np.ndarray]) -> AssetRisk:
        spot_price = float(history["spot"][-1])
        perp_price = float(history["perp"][-1])
        ratio = metrics.hedge_ratio(
            metrics.log_returns(history["spot"]),
            metrics.log_returns(history["perp"]),
        )

        # Real-time option Greeks from Black-Scholes on live spot.
        opt_delta = opt_gamma = opt_theta = opt_vega = 0.0
        for pos in self.portfolio.option_positions(asset):
            meta = pos.meta
            t_years = max((meta.get("expiry_ts", 0) - time.time()) / (365 * 86400), 0.0)
            g = black_scholes_greeks(
                spot=spot_price,
                strike=float(meta.get("strike", spot_price)),
                t_years=t_years,
                vol=float(meta.get("iv", 0.6)),
                rate=self.risk_free_rate,
                option_type=meta.get("option_type", "put"),
            )
            sign = 1.0 if pos.side == "long" else -1.0
            opt_delta += sign * pos.size * g.delta
            opt_gamma += sign * pos.size * g.gamma
            opt_theta += sign * pos.size * g.theta
            opt_vega += sign * pos.size * g.vega

        return AssetRisk(
            asset=asset,
            spot_price=spot_price,
            perp_price=perp_price,
            spot_units=self.portfolio.spot_delta_units(asset),
            perp_hedge_units=self.portfolio.perp_hedge_units(asset),
            option_delta_units=opt_delta,
            option_gamma=opt_gamma,
            option_theta=opt_theta,
            option_vega=opt_vega,
            hedge_ratio=ratio,
        )

    async def snapshot(self) -> RiskReport:
        assets = self.portfolio.assets()
        if not assets:
            report = RiskReport(
                timestamp=time.time(), assets={}, portfolio_value=0.0,
                var_parametric=0.0, var_historical=0.0, max_drawdown=0.0,
                correlations=None,
            )
            self.last_report = report
            return report

        histories = dict(zip(assets, await asyncio.gather(*(
            self.exchanges.get_spot_and_perp_history(a, self.timeframe, self.lookback)
            for a in assets
        ))))
        self._last_histories = histories
        asset_risks = {a: await self._asset_risk(a, histories[a]) for a in assets}

        # Portfolio value series from net delta exposure per asset — this is
        # what the hedges actually change, so VaR/drawdown reflect hedging.
        min_len = min(len(h["spot"]) for h in histories.values())
        value_series = np.zeros(min_len)
        for a in assets:
            prices = histories[a]["spot"][-min_len:]
            value_series += asset_risks[a].net_delta_units * prices
        gross_value = sum(r.gross_notional for r in asset_risks.values())

        exposure = float(np.abs(value_series[-1]))
        if exposure > 1.0:
            port_returns = np.diff(value_series) / np.abs(value_series[:-1]).clip(min=1e-9)
            # scale hourly VaR to 1 day
            horizon = 24.0 if self.timeframe == "1h" else 1.0
            var_p = metrics.parametric_var(port_returns, exposure, 0.95, horizon)
            var_h = metrics.historical_var(port_returns, exposure, 0.95) * np.sqrt(horizon)
            mdd = metrics.max_drawdown(np.abs(value_series))
        else:
            var_p = var_h = mdd = 0.0  # fully hedged book carries ~no direction

        corr = None
        if len(assets) >= 2:
            corr = metrics.correlation_matrix({
                a: metrics.log_returns(histories[a]["spot"]) for a in assets
            })

        report = RiskReport(
            timestamp=time.time(),
            assets=asset_risks,
            portfolio_value=gross_value,
            var_parametric=float(var_p),
            var_historical=float(var_h),
            max_drawdown=float(mdd),
            correlations=corr,
        )
        report.breaches = evaluate(
            self.thresholds.thresholds,
            {a: r.net_delta_usd for a, r in asset_risks.items()},
            report.var_parametric,
            max(exposure, 1e-9),
        )
        self.last_report = report
        return report

    # -- hedge construction ----------------------------------------------------

    async def propose_for_asset(
        self,
        asset: str,
        report: RiskReport,
        strategies: Optional[List[str]] = None,
        min_notional: Optional[float] = None,
    ) -> List[HedgeProposal]:
        """Build hedge proposals for one asset across the requested strategies."""
        strategies = strategies or list(ALL_STRATEGIES)
        min_notional = (self.thresholds.thresholds.min_hedge_notional
                        if min_notional is None else min_notional)
        risk = report.assets[asset]
        proposals: List[HedgeProposal] = []

        if "perp" in strategies:
            hedge_units = risk.hedge_ratio.beta * risk.net_delta_units
            plan = None
            if abs(hedge_units) * risk.perp_price >= min_notional:
                side = "sell" if hedge_units > 0 else "buy"
                try:
                    plan = await self.router.route(
                        perp_symbol(f"{asset}/USDT"), side, abs(hedge_units)
                    )
                except Exception as err:  # noqa: BLE001 - routing is best-effort
                    logger.warning("Routing failed for %s: %s", asset, err)
            p = build_perp_proposal(asset, risk.net_delta_units, risk.hedge_ratio,
                                    plan, risk.perp_price, min_notional)
            if p:
                proposals.append(p)

        wants_puts = "protective_put" in strategies or "collar" in strategies
        wants_calls = "covered_call" in strategies or "collar" in strategies
        puts = calls = []
        try:
            if wants_puts and risk.net_delta_units > 0:
                puts = await self.exchanges.get_option_candidates(asset, "put")
            if wants_calls and risk.spot_units > 0:
                calls = await self.exchanges.get_option_candidates(asset, "call")
        except Exception as err:  # noqa: BLE001 - options venue optional
            logger.warning("Option chain lookup failed for %s: %s", asset, err)

        if "protective_put" in strategies:
            p = build_protective_put(asset, risk.net_delta_units, puts, min_notional)
            if p:
                proposals.append(p)
        if "covered_call" in strategies:
            p = build_covered_call(asset, risk.spot_units, calls, min_notional)
            if p:
                proposals.append(p)
        if "collar" in strategies:
            p = build_collar(asset, risk.net_delta_units, puts, calls, min_notional)
            if p:
                proposals.append(p)
        return proposals

    async def propose_hedges(self, report: RiskReport) -> List[HedgeProposal]:
        """Hedge proposals for every delta breach in the report. The
        configured auto-hedge strategy is always included so auto mode can
        act on it."""
        strategies = ["perp", "protective_put", "collar"]
        auto = self.thresholds.thresholds.auto_strategy
        if auto in ALL_STRATEGIES and auto not in strategies:
            strategies.append(auto)
        proposals: List[HedgeProposal] = []
        for breach in report.breaches:
            if breach.metric != "delta":
                continue
            proposals.extend(await self.propose_for_asset(
                breach.asset, report, strategies=strategies,
            ))
        return proposals

    async def propose_rebalances(self, report: RiskReport) -> List[HedgeProposal]:
        """Dynamic hedging: rebalance orders for hedged assets whose residual
        delta has drifted outside the rebalance band (but not yet breached)."""
        t = self.thresholds.thresholds
        breached = {b.asset for b in report.breaches if b.metric == "delta"}
        proposals: List[HedgeProposal] = []
        for asset, risk in report.assets.items():
            if asset in breached or not risk.has_hedges:
                continue
            if abs(risk.net_delta_usd) <= t.rebalance_band_usd:
                continue
            for p in await self.propose_for_asset(asset, report, strategies=["perp"]):
                proposals.append(HedgeProposal(
                    strategy=p.strategy, label="Rebalance (dynamic hedge)",
                    asset=p.asset, orders=p.orders, delta_impact=p.delta_impact,
                    rationale="Residual delta drifted outside the "
                              f"${t.rebalance_band_usd:,.0f} band. " + p.rationale,
                ))
        return proposals

    # -- execution ---------------------------------------------------------------

    async def execute_hedge(
        self, order: HedgeOrder, fraction: float = 1.0, strategy: str = "manual"
    ) -> Position:
        """Paper-trade one hedge leg: record a fill at the current mark price
        and journal the execution (size, fill, slippage, fees).

        `fraction` < 1 supports partial hedging / gradual adjustment.
        """
        size = order.size * fraction
        asset = order.instrument.split("/")[0].split("-")[0]
        if order.kind == "perp":
            fill = await self.exchanges.get_perp_price(asset)
            position = Position(
                symbol=order.instrument, side=order.side, size=size,
                entry_price=fill, kind=PERP_HEDGE,
                exchange=f"{order.venue} (paper)",
            )
        else:
            fill = order.est_price
            position = Position(
                symbol=order.instrument, side=order.side, size=size,
                entry_price=fill, kind=OPTION_HEDGE, exchange="deribit (paper)",
                meta=order.meta,
            )
        self.portfolio.add(position)
        if self.journal is not None:
            self.journal.record(HedgeRecord(
                asset=asset, instrument=order.instrument, kind=order.kind,
                side=order.side, size=size, fill_price=fill, strategy=strategy,
                venue=order.venue,
                slippage_usd=(order.cost.slippage_usd * fraction) if order.cost else 0.0,
                fee_usd=(order.cost.fee_usd * fraction) if order.cost else 0.0,
                position_id=position.id,
            ))
        logger.info("Executed paper hedge: %s %s %s @ %s (fraction %.0f%%)",
                    order.side, size, order.instrument, fill, fraction * 100)
        return position

    async def execute_proposal(
        self, proposal: HedgeProposal, fraction: float = 1.0
    ) -> List[Position]:
        """Execute every leg of a proposal (e.g. both collar legs)."""
        return [await self.execute_hedge(o, fraction, strategy=proposal.strategy)
                for o in proposal.orders]

    # -- analytics ---------------------------------------------------------------

    def _option_mark(self, pos: Position, spot: float) -> float:
        """Current Black-Scholes value of an option position per contract."""
        meta = pos.meta
        t_years = max((meta.get("expiry_ts", 0) - time.time()) / (365 * 86400), 0.0)
        return black_scholes_greeks(
            spot=spot, strike=float(meta.get("strike", spot)), t_years=t_years,
            vol=float(meta.get("iv", 0.6)), rate=self.risk_free_rate,
            option_type=meta.get("option_type", "put"),
        ).price

    def _priced_positions(self, report: RiskReport):
        """(position, current unit price) pairs for P&L calculations."""
        pairs = []
        for pos in self.portfolio.all():
            risk = report.assets.get(pos.base_asset)
            if risk is None:
                continue
            if pos.kind == SPOT:
                price = risk.spot_price
            elif pos.kind == PERP_HEDGE:
                price = risk.perp_price
            else:
                price = self._option_mark(pos, risk.spot_price)
            pairs.append((pos, price))
        return pairs

    def pnl_attribution(self, report: RiskReport):
        """Real-time P&L attribution: spot vs perp vs options vs hedge costs."""
        costs = self.journal.costs_by_asset() if self.journal else {}
        return attribution.attribute(self._priced_positions(report), costs)

    def stress_test(self, report: RiskReport) -> List[stress.StressResult]:
        """Portfolio P&L under standard market shock scenarios."""
        spot_prices = {a: r.spot_price for a, r in report.assets.items()}
        return stress.stress_portfolio(
            self.portfolio.all(), spot_prices, self.risk_free_rate,
        )

    def _value_paths(self, report: RiskReport):
        """(unhedged, hedged) portfolio value paths over the lookback window,
        with the *current* books applied retrospectively."""
        if not self._last_histories:
            return None, None
        min_len = min(len(h["spot"]) for h in self._last_histories.values())
        unhedged = np.zeros(min_len)
        hedged = np.zeros(min_len)
        for a, r in report.assets.items():
            prices = self._last_histories[a]["spot"][-min_len:]
            unhedged += r.spot_units * prices
            hedged += r.net_delta_units * prices
        return unhedged, hedged

    def hedge_effectiveness(self, report: RiskReport):
        """Hedging effectiveness & cost-benefit: variance reduction, VaR
        before/after, drawdowns, and journaled costs. Applies the current
        hedge book retrospectively over the lookback window."""
        unhedged, hedged = self._value_paths(report)
        if unhedged is None:
            return None
        costs = (sum(self.journal.costs_by_asset().values())
                 if self.journal else 0.0)
        horizon = 24.0 if self.timeframe == "1h" else 1.0
        return effectiveness.compute(unhedged, hedged, costs, horizon)

    async def propose_portfolio_hedge(self, report: RiskReport):
        """Multi-asset hedging: beta-sized perp hedges for every exposed
        asset at once, with portfolio VaR before/after the full program."""
        proposals: List[HedgeProposal] = []
        residual_units: Dict[str, float] = {}
        for asset, risk in report.assets.items():
            residual_units[asset] = risk.net_delta_units
            if abs(risk.net_delta_usd) < max(
                    self.thresholds.thresholds.min_hedge_notional, 50.0):
                continue
            for p in await self.propose_for_asset(asset, report, strategies=["perp"]):
                proposals.append(p)
                residual_units[asset] = risk.net_delta_units + p.delta_impact

        var_after = 0.0
        if self._last_histories and proposals:
            min_len = min(len(h["spot"]) for h in self._last_histories.values())
            series = np.zeros(min_len)
            for a in report.assets:
                series += residual_units.get(a, 0.0) * \
                    self._last_histories[a]["spot"][-min_len:]
            exposure = float(np.abs(series[-1]))
            if exposure > 1.0:
                rets = np.diff(series) / np.abs(series[:-1]).clip(min=1e-9)
                horizon = 24.0 if self.timeframe == "1h" else 1.0
                var_after = metrics.parametric_var(rets, exposure, 0.95, horizon)
        return proposals, report.var_parametric, float(var_after)

    async def forecast_asset(self, asset: str, horizon: int = 24) -> dict:
        """ML vol forecasts + hedge-timing signal for one asset."""
        closes = await self.exchanges.get_close_series(
            f"{asset}/USDT", self.timeframe, self.lookback + 100)
        returns = metrics.log_returns(closes)
        ppy = 24 * 365 if self.timeframe == "1h" else 365
        forecasts = vol_forecast.forecast_all(returns, horizon, ppy)
        realized = vol_forecast.realized_vol(returns, 24) * (ppy ** 0.5)

        implied = None
        try:
            atm = await self.exchanges.get_option_candidates(asset, "put", count=1)
            if atm:
                implied = atm[0].mark_iv
        except Exception as err:  # noqa: BLE001 - IV comparison is optional
            logger.warning("IV lookup failed for %s: %s", asset, err)

        signal = vol_forecast.hedge_timing(
            forecasts["ensemble"].sigma_annual, realized, implied)
        return {"forecasts": forecasts, "realized_annual": realized,
                "implied": implied, "signal": signal,
                "spot": float(closes[-1])}

    def hedge_status(self, asset: str, report: RiskReport) -> dict:
        """Current hedge book for one asset: positions, P&L, coverage, costs."""
        risk = report.assets[asset]
        hedges = []
        for pos, price in self._priced_positions(report):
            if pos.base_asset == asset and pos.kind in (PERP_HEDGE, OPTION_HEDGE):
                hedges.append({
                    "position": pos,
                    "current_price": price,
                    "pnl": attribution.position_pnl(pos, price),
                })
        hedge_delta = risk.perp_hedge_units + risk.option_delta_units
        coverage = (min(abs(hedge_delta) / abs(risk.spot_units), 1.0) * 100.0
                    if risk.spot_units else 0.0)
        summary = self.journal.summary(asset) if self.journal else None
        return {"risk": risk, "hedges": hedges, "coverage_pct": coverage,
                "journal": summary}


class RiskMonitor:
    """Background loop: snapshots risk, auto-hedges or asks for confirmation,
    and dynamically rebalances existing hedges."""

    def __init__(
        self,
        engine: RiskEngine,
        interval: int,
        on_alert: Callable[[AlertEvent], Awaitable[None]],
        alert_store: Optional[AlertStore] = None,
        on_custom_alert: Optional[Callable] = None,
        on_summary: Optional[Callable[[RiskReport], Awaitable[None]]] = None,
    ):
        self.engine = engine
        self.interval = interval
        self.on_alert = on_alert
        self.alert_store = alert_store
        self.on_custom_alert = on_custom_alert
        self.on_summary = on_summary
        self._task: Optional[asyncio.Task] = None
        self._muted_until: float = 0.0
        self._last_summary: float = time.time()

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        if not self.running:
            self._task = asyncio.create_task(self._run(), name="risk-monitor")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def mute(self, seconds: float) -> None:
        self._muted_until = time.time() + seconds

    def _split_auto(self, proposals: List[HedgeProposal]):
        """In auto mode, proposals matching the configured auto strategy
        execute immediately — unless the trade is large, in which case the
        user must confirm (per requirement)."""
        t = self.engine.thresholds.thresholds
        to_execute, to_confirm = [], []
        for p in proposals:
            if (t.auto_hedge and p.strategy == t.auto_strategy
                    and p.total_notional <= t.large_trade_usd):
                to_execute.append(p)
            else:
                to_confirm.append(p)
        return to_execute, to_confirm

    async def _check_custom_alerts(self, report: RiskReport) -> None:
        if self.alert_store is None or self.on_custom_alert is None:
            return
        for alert, observed in self.alert_store.check(report):
            try:
                await self.on_custom_alert(alert, observed)
            except Exception as err:  # noqa: BLE001
                logger.warning("Custom alert notification failed: %s", err)

    async def _maybe_summary(self, report: RiskReport) -> None:
        hours = self.engine.thresholds.thresholds.summary_interval_hours
        if self.on_summary is None or hours <= 0:
            return
        if time.time() - self._last_summary >= hours * 3600:
            self._last_summary = time.time()
            await self.on_summary(report)

    async def _cycle(self) -> None:
        t = self.engine.thresholds.thresholds
        if not t.monitoring_enabled:
            return
        report = await self.engine.snapshot()
        muted = time.time() < self._muted_until

        await self._check_custom_alerts(report)
        await self._maybe_summary(report)

        if report.breaches and not muted:
            proposals = await self.engine.propose_hedges(report)
            to_execute, to_confirm = self._split_auto(proposals)
            executed = []
            for p in to_execute:
                await self.engine.execute_proposal(p)
                executed.append(p)
            await self.on_alert(AlertEvent(
                kind="breach", report=report, executed=executed,
                proposed=to_confirm, auto=t.auto_hedge,
            ))
            return

        if t.dynamic_rebalance and not muted:
            rebalances = await self.engine.propose_rebalances(report)
            if rebalances:
                to_execute, to_confirm = self._split_auto(rebalances)
                executed = []
                for p in to_execute:
                    await self.engine.execute_proposal(p)
                    executed.append(p)
                await self.on_alert(AlertEvent(
                    kind="rebalance", report=report, executed=executed,
                    proposed=to_confirm, auto=t.auto_hedge,
                ))

    async def _run(self) -> None:
        while True:
            try:
                await self._cycle()
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001 - keep the monitor alive
                logger.exception("Risk monitor cycle failed: %s", err)
            await asyncio.sleep(self.interval)
