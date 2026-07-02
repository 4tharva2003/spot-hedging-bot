"""Stress testing: revalue the whole portfolio under market shock scenarios.

Spot and perpetual positions are shocked linearly; option positions are fully
repriced with Black-Scholes at the shocked spot and shocked implied vol, so
convexity (gamma) and vega effects are captured — this is where option hedges
prove their worth in a crash.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Sequence

from ..portfolio.models import OPTION_HEDGE, Position
from .greeks import black_scholes_greeks


@dataclass(frozen=True)
class Scenario:
    name: str
    price_shock: float      # relative, -0.10 = spot down 10%
    vol_shock: float = 0.0  # relative, +0.50 = IV up 50%


STANDARD_SCENARIOS: List[Scenario] = [
    Scenario("Crash −30%, vol ×2", -0.30, 1.00),
    Scenario("Sell-off −20%, vol +50%", -0.20, 0.50),
    Scenario("Dip −10%, vol +25%", -0.10, 0.25),
    Scenario("Drift −5%", -0.05, 0.00),
    Scenario("Rally +5%", 0.05, 0.00),
    Scenario("Rally +10%", 0.10, 0.00),
    Scenario("Melt-up +20%, vol +50%", 0.20, 0.50),
    Scenario("Vol spike only (+75%)", 0.00, 0.75),
]


@dataclass(frozen=True)
class StressResult:
    scenario: Scenario
    pnl_usd: float
    pnl_pct: float  # of gross notional


def _option_value(pos: Position, spot: float, vol_mult: float,
                  rate: float, now: float) -> float:
    meta = pos.meta
    t_years = max((meta.get("expiry_ts", 0) - now) / (365 * 86400), 0.0)
    g = black_scholes_greeks(
        spot=spot,
        strike=float(meta.get("strike", spot)),
        t_years=t_years,
        vol=max(float(meta.get("iv", 0.6)) * (1.0 + vol_mult), 1e-4),
        rate=rate,
        option_type=meta.get("option_type", "put"),
    )
    return g.price


def stress_portfolio(
    positions: Sequence[Position],
    spot_prices: Dict[str, float],
    rate: float = 0.05,
    scenarios: Sequence[Scenario] = tuple(STANDARD_SCENARIOS),
    now: float | None = None,
) -> List[StressResult]:
    """P&L of the current portfolio under each scenario.

    Linear instruments move by delta; options are repriced (base value at
    current spot/IV vs. shocked value), so the result reflects the true
    convex payoff of option hedges.
    """
    now = time.time() if now is None else now
    gross = sum(
        abs(p.size) * spot_prices.get(p.base_asset, 0.0)
        for p in positions if p.kind != OPTION_HEDGE
    ) or 1.0

    results: List[StressResult] = []
    for sc in scenarios:
        pnl = 0.0
        for pos in positions:
            spot = spot_prices.get(pos.base_asset)
            if spot is None:
                continue
            sign = 1.0 if pos.side == "long" else -1.0
            if pos.kind == OPTION_HEDGE:
                base = _option_value(pos, spot, 0.0, rate, now)
                shocked = _option_value(pos, spot * (1 + sc.price_shock),
                                        sc.vol_shock, rate, now)
                pnl += sign * (shocked - base) * pos.size
            else:
                pnl += sign * pos.size * spot * sc.price_shock
        results.append(StressResult(scenario=sc, pnl_usd=pnl,
                                    pnl_pct=pnl / gross * 100.0))
    return results
