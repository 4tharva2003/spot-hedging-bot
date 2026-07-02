"""Real-time P&L attribution.

Decomposes portfolio P&L (vs. each position's entry price) into spot,
perpetual-hedge and option-hedge components, minus cumulative hedging
transaction costs — answering "what did the hedges earn/cost me?".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from ..portfolio.models import OPTION_HEDGE, PERP_HEDGE, SPOT, Position


def position_pnl(position: Position, current_price: float) -> float:
    """Unrealised P&L of one position in USD (sign-aware)."""
    sign = 1.0 if position.side == "long" else -1.0
    return sign * (current_price - position.entry_price) * position.size


@dataclass
class PnLBreakdown:
    asset: str
    spot_pnl: float = 0.0
    perp_pnl: float = 0.0
    option_pnl: float = 0.0
    hedge_costs: float = 0.0    # cumulative slippage + fees from the journal

    @property
    def hedge_pnl(self) -> float:
        """What the hedging book contributed, net of transaction costs."""
        return self.perp_pnl + self.option_pnl - self.hedge_costs

    @property
    def net_pnl(self) -> float:
        return self.spot_pnl + self.hedge_pnl


def attribute(
    priced_positions: List[Tuple[Position, float]],
    costs_by_asset: Dict[str, float],
) -> Dict[str, PnLBreakdown]:
    """Per-asset P&L attribution.

    Args:
        priced_positions: (position, current price per unit) pairs — option
            positions should be priced with a current model/mark value.
        costs_by_asset: cumulative hedging costs from the trade journal.
    """
    out: Dict[str, PnLBreakdown] = {}
    for pos, price in priced_positions:
        b = out.setdefault(pos.base_asset, PnLBreakdown(asset=pos.base_asset))
        pnl = position_pnl(pos, price)
        if pos.kind == SPOT:
            b.spot_pnl += pnl
        elif pos.kind == PERP_HEDGE:
            b.perp_pnl += pnl
        elif pos.kind == OPTION_HEDGE:
            b.option_pnl += pnl
    for asset, cost in costs_by_asset.items():
        if asset in out:
            out[asset].hedge_costs += cost
    return out


def totals(breakdowns: Dict[str, PnLBreakdown]) -> PnLBreakdown:
    t = PnLBreakdown(asset="TOTAL")
    for b in breakdowns.values():
        t.spot_pnl += b.spot_pnl
        t.perp_pnl += b.perp_pnl
        t.option_pnl += b.option_pnl
        t.hedge_costs += b.hedge_costs
    return t
