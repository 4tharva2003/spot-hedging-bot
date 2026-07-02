"""Configurable risk thresholds that trigger hedging actions."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class RiskThresholds:
    max_delta_usd: float = 10_000.0   # global |net delta| limit in USD
    max_var_pct: float = 5.0          # 1-day 95% VaR as % of portfolio value
    auto_hedge: bool = False          # hedge automatically vs. ask via Telegram
    min_hedge_notional: float = 100.0 # ignore dust breaches below this size
    # Per-asset delta limits set via /monitor_risk (override max_delta_usd)
    asset_delta_limits: Dict[str, float] = field(default_factory=dict)
    # Risk monitoring service master switch (Start/Stop via Telegram)
    monitoring_enabled: bool = True
    # Dynamic hedging: rebalance existing hedges when residual delta drifts
    dynamic_rebalance: bool = True
    rebalance_band_usd: float = 2_000.0
    # Auto-executed trades above this notional still require user confirmation
    large_trade_usd: float = 25_000.0
    # Strategy used by automated hedging (set via /auto_hedge STRATEGY THRESHOLD)
    auto_strategy: str = "perp"
    # Periodic risk summary push interval in hours (0 = off)
    summary_interval_hours: float = 24.0

    def delta_limit(self, asset: str) -> float:
        return self.asset_delta_limits.get(asset, self.max_delta_usd)


@dataclass(frozen=True)
class Breach:
    metric: str      # "delta" | "var"
    asset: str       # asset concerned, or "PORTFOLIO"
    value: float
    limit: float
    message: str


class ThresholdStore:
    """Runtime-adjustable thresholds persisted to JSON (set via Telegram)."""

    def __init__(self, path: Path, defaults: RiskThresholds):
        self._path = path
        self.thresholds = defaults
        if path.exists():
            data = json.loads(path.read_text())
            known = {k: v for k, v in data.items() if hasattr(defaults, k)}
            self.thresholds = RiskThresholds(**{**asdict(defaults), **known})

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(asdict(self.thresholds), indent=2))

    def update(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if not hasattr(self.thresholds, key):
                raise KeyError(key)
            setattr(self.thresholds, key, value)
        self.save()

    def set_asset_limit(self, asset: str, limit: float) -> None:
        self.thresholds.asset_delta_limits[asset.upper()] = limit
        self.save()


def evaluate(
    thresholds: RiskThresholds,
    net_delta_usd_by_asset: dict,
    var_usd: float,
    portfolio_value: float,
) -> List[Breach]:
    """Compare current risk against configured limits."""
    breaches: List[Breach] = []

    for asset, delta_usd in net_delta_usd_by_asset.items():
        limit = thresholds.delta_limit(asset)
        if abs(delta_usd) > limit and abs(delta_usd) >= thresholds.min_hedge_notional:
            breaches.append(Breach(
                metric="delta",
                asset=asset,
                value=delta_usd,
                limit=limit,
                message=(
                    f"{asset} net delta ${delta_usd:,.0f} exceeds "
                    f"limit ${limit:,.0f}"
                ),
            ))

    if portfolio_value > 0:
        var_pct = 100.0 * var_usd / portfolio_value
        if var_pct > thresholds.max_var_pct:
            breaches.append(Breach(
                metric="var",
                asset="PORTFOLIO",
                value=var_pct,
                limit=thresholds.max_var_pct,
                message=(
                    f"Portfolio 1-day 95% VaR {var_pct:.2f}% exceeds "
                    f"limit {thresholds.max_var_pct:.2f}%"
                ),
            ))

    return breaches
