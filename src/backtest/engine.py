"""Backtesting framework for hedging strategies.

Replays a delta-hedging policy over a historical price series and compares
the hedged book against the unhedged one: variance reduction, drawdowns,
transaction costs and rebalance counts. The core is a pure function over
numpy arrays, so it is deterministic and unit-testable; the Telegram command
feeds it live OHLCV history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from ..risk import metrics


@dataclass(frozen=True)
class BacktestConfig:
    spot_units: float = 1.0        # long spot position being hedged
    mode: str = "threshold"        # "threshold" | "periodic" | "static"
    threshold_usd: float = 5_000.0 # rebalance when |net delta| exceeds this
    rebalance_every: int = 24      # bars, for periodic mode
    beta: float = 1.0              # hedge ratio
    cost_bps: float = 7.0          # round-trip taker cost per rebalance trade


@dataclass
class BacktestResult:
    config: BacktestConfig
    bars: int
    unhedged_equity: np.ndarray    # spot value path
    hedged_equity: np.ndarray      # spot + hedge P&L − costs
    n_rebalances: int
    total_costs: float
    unhedged_pnl: float
    hedged_pnl: float
    variance_reduction: float      # 1 − var(hedged Δ)/var(unhedged Δ)
    max_dd_unhedged: float
    max_dd_hedged: float
    hedge_units_path: List[float] = field(default_factory=list)

    @property
    def cost_bps_of_notional(self) -> float:
        notional = float(self.unhedged_equity[0])
        return self.total_costs / notional * 1e4 if notional else 0.0


def backtest_delta_hedge(closes: np.ndarray, config: BacktestConfig) -> BacktestResult:
    """Replay a perp delta-hedge policy over a close-price series.

    Policy:
      * ``threshold`` — rebalance to a full beta hedge whenever the residual
        net delta (in USD) drifts beyond ``threshold_usd`` (dynamic hedging).
      * ``periodic``  — rebalance every ``rebalance_every`` bars (calendar
        rebalancing).
      * ``static``    — hedge once at the start and never touch it again.

    Fills are assumed at the close with ``cost_bps`` transaction cost on the
    traded notional (taker fee + expected slippage).
    """
    p = np.asarray(closes, dtype=float)
    n = len(p)
    if n < 3:
        raise ValueError("need at least 3 price bars")
    su = config.spot_units

    hedge_units = 0.0      # signed; negative = short perp
    hedge_pnl = 0.0
    costs = 0.0
    n_rebalances = 0
    unhedged = np.empty(n)
    hedged = np.empty(n)
    hedge_path: List[float] = []

    def rebalance(i: int) -> None:
        nonlocal hedge_units, costs, n_rebalances
        target = -config.beta * su
        trade = target - hedge_units
        if abs(trade) * p[i] < 1e-9:
            return
        costs += abs(trade) * p[i] * config.cost_bps / 1e4
        hedge_units = target
        n_rebalances += 1

    # initial state: hedge on bar 0 (all modes hedge at inception)
    rebalance(0)
    unhedged[0] = su * p[0]
    hedged[0] = su * p[0] - costs
    hedge_path.append(hedge_units)

    for i in range(1, n):
        hedge_pnl += hedge_units * (p[i] - p[i - 1])
        net_delta_usd = (su + hedge_units) * p[i]
        if config.mode == "threshold" and abs(net_delta_usd) > config.threshold_usd:
            rebalance(i)
        elif config.mode == "periodic" and i % config.rebalance_every == 0:
            rebalance(i)
        unhedged[i] = su * p[i]
        hedged[i] = su * p[i] + hedge_pnl - costs
        hedge_path.append(hedge_units)

    d_unhedged = np.diff(unhedged)
    d_hedged = np.diff(hedged)
    var_u = float(np.var(d_unhedged, ddof=1))
    var_h = float(np.var(d_hedged, ddof=1))
    return BacktestResult(
        config=config,
        bars=n,
        unhedged_equity=unhedged,
        hedged_equity=hedged,
        n_rebalances=n_rebalances,
        total_costs=costs,
        unhedged_pnl=float(unhedged[-1] - unhedged[0]),
        hedged_pnl=float(hedged[-1] - hedged[0]),
        variance_reduction=(1.0 - var_h / var_u) if var_u > 0 else 0.0,
        max_dd_unhedged=metrics.max_drawdown(unhedged),
        max_dd_hedged=metrics.max_drawdown(hedged),
        hedge_units_path=hedge_path,
    )


def compare_modes(closes: np.ndarray, spot_units: float,
                  threshold_usd: float, cost_bps: float = 7.0) -> List[BacktestResult]:
    """Backtest all three policies on the same series for comparison."""
    return [
        backtest_delta_hedge(closes, BacktestConfig(
            spot_units=spot_units, mode=mode, threshold_usd=threshold_usd,
            cost_bps=cost_bps,
        ))
        for mode in ("threshold", "periodic", "static")
    ]
