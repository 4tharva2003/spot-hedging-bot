"""Smart order routing with slippage estimation and transaction cost analysis.

For a given hedge size the router:
  1. pulls live order books from every configured venue,
  2. walks each book to estimate the volume-weighted fill price (slippage),
  3. adds venue taker fees to get an all-in cost per venue,
  4. greedily fills across the merged, fee-adjusted book to produce a
     split-venue execution plan that minimises total cost.

All quantities are in base-asset units; costs are reported in USD.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Approximate taker fees (bps) on public tier — good enough for cost ranking.
SPOT_TAKER_BPS = {"okx": 10.0, "bybit": 10.0, "binance": 10.0, "kucoin": 10.0}
PERP_TAKER_BPS = {"okx": 5.0, "bybit": 5.5, "binance": 4.5, "kucoin": 6.0}


def taker_fee_bps(venue: str, symbol: str) -> float:
    table = PERP_TAKER_BPS if ":" in symbol else SPOT_TAKER_BPS
    return table.get(venue, 10.0)


@dataclass(frozen=True)
class CostEstimate:
    """All-in transaction cost analysis for one fill."""
    venue: str
    mid: float               # mid price at quote time
    vwap: float              # estimated volume-weighted fill price
    slippage_bps: float      # (vwap vs mid) in basis points, signed
    fee_bps: float
    slippage_usd: float
    fee_usd: float
    total_cost_usd: float    # slippage + fees
    fillable: bool = True    # book had enough depth for the full size


def walk_book(levels: Sequence[Tuple[float, float]], size: float) -> Tuple[float, float]:
    """Walk price levels [(price, qty), ...]; return (vwap, filled_qty)."""
    remaining, cost, filled = size, 0.0, 0.0
    for price, qty in levels:
        take = min(float(qty), remaining)
        cost += take * float(price)
        filled += take
        remaining -= take
        if remaining <= 1e-12:
            break
    if filled == 0:
        return 0.0, 0.0
    return cost / filled, filled


def estimate_cost(venue: str, symbol: str, side: str, size: float, orderbook: dict) -> CostEstimate:
    """TCA for filling `size` on one venue. side: 'buy' | 'sell'."""
    bids, asks = orderbook.get("bids") or [], orderbook.get("asks") or []
    if not bids or not asks:
        raise ValueError(f"empty order book on {venue} for {symbol}")
    mid = (float(bids[0][0]) + float(asks[0][0])) / 2.0
    levels = asks if side == "buy" else bids
    vwap, filled = walk_book(levels, size)
    fillable = filled >= size * 0.999
    slip_per_unit = (vwap - mid) if side == "buy" else (mid - vwap)
    fee_bps = taker_fee_bps(venue, symbol)
    slippage_usd = slip_per_unit * size
    fee_usd = vwap * size * fee_bps / 1e4
    return CostEstimate(
        venue=venue,
        mid=mid,
        vwap=vwap,
        slippage_bps=slip_per_unit / mid * 1e4,
        fee_bps=fee_bps,
        slippage_usd=slippage_usd,
        fee_usd=fee_usd,
        total_cost_usd=slippage_usd + fee_usd,
        fillable=fillable,
    )


@dataclass(frozen=True)
class VenueAllocation:
    venue: str
    size: float
    vwap: float


@dataclass(frozen=True)
class RoutedPlan:
    """Cost-minimising execution plan, possibly split across venues."""
    symbol: str
    side: str                # "buy" | "sell"
    size: float
    allocations: List[VenueAllocation]
    cost: CostEstimate       # blended TCA for the whole plan
    venue_quotes: List[CostEstimate] = field(default_factory=list)

    @property
    def venues(self) -> str:
        return "+".join(a.venue for a in self.allocations)


def merge_route(
    books_by_venue: Dict[str, dict], symbol: str, side: str, size: float
) -> RoutedPlan:
    """Greedy fill across the merged fee-adjusted book of all venues."""
    entries: List[Tuple[float, float, float, str]] = []  # (eff_price, raw, qty, venue)
    mids: List[float] = []
    for venue, ob in books_by_venue.items():
        bids, asks = ob.get("bids") or [], ob.get("asks") or []
        if not bids or not asks:
            continue
        mids.append((float(bids[0][0]) + float(asks[0][0])) / 2.0)
        fee = taker_fee_bps(venue, symbol) / 1e4
        levels = asks if side == "buy" else bids
        for price, qty in levels:
            price = float(price)
            eff = price * (1 + fee) if side == "buy" else price * (1 - fee)
            entries.append((eff, price, float(qty), venue))
    if not entries:
        raise ValueError(f"no order book depth for {symbol}")

    entries.sort(key=lambda e: e[0], reverse=(side == "sell"))
    mid = sum(mids) / len(mids)

    remaining = size
    filled = 0.0
    raw_cost = 0.0
    fee_usd = 0.0
    per_venue: Dict[str, Tuple[float, float]] = {}  # venue -> (qty, cost)
    for eff, raw, qty, venue in entries:
        take = min(qty, remaining)
        raw_cost += take * raw
        fee_usd += take * abs(eff - raw)
        q, c = per_venue.get(venue, (0.0, 0.0))
        per_venue[venue] = (q + take, c + take * raw)
        filled += take
        remaining -= take
        if remaining <= 1e-12:
            break

    vwap = raw_cost / filled if filled else 0.0
    slip_per_unit = (vwap - mid) if side == "buy" else (mid - vwap)
    slippage_usd = slip_per_unit * filled
    allocations = [
        VenueAllocation(venue=v, size=q, vwap=c / q)
        for v, (q, c) in sorted(per_venue.items(), key=lambda kv: -kv[1][0])
    ]
    blended = CostEstimate(
        venue="+".join(a.venue for a in allocations),
        mid=mid,
        vwap=vwap,
        slippage_bps=slip_per_unit / mid * 1e4 if mid else 0.0,
        fee_bps=fee_usd / (vwap * filled) * 1e4 if filled else 0.0,
        slippage_usd=slippage_usd,
        fee_usd=fee_usd,
        total_cost_usd=slippage_usd + fee_usd,
        fillable=filled >= size * 0.999,
    )
    return RoutedPlan(symbol=symbol, side=side, size=size,
                      allocations=allocations, cost=blended)


class SmartOrderRouter:
    """Routes hedge orders across venues using live order books."""

    def __init__(self, exchange_manager, depth: int = 50):
        self.manager = exchange_manager
        self.depth = depth

    async def _books(self, symbol: str) -> Dict[str, dict]:
        async def fetch(venue: str):
            try:
                return venue, await self.manager.fetch_orderbook(venue, symbol, self.depth)
            except Exception as err:  # noqa: BLE001 - venue may be blocked/down
                logger.warning("order book %s failed on %s: %s", symbol, venue, err)
                return venue, None

        results = await asyncio.gather(*(fetch(v) for v in self.manager.venue_names))
        return {v: ob for v, ob in results if ob}

    async def quotes(self, symbol: str, side: str, size: float) -> List[CostEstimate]:
        """Per-venue TCA, cheapest first."""
        books = await self._books(symbol)
        quotes = []
        for venue, ob in books.items():
            try:
                quotes.append(estimate_cost(venue, symbol, side, size, ob))
            except ValueError:
                continue
        quotes.sort(key=lambda q: (not q.fillable, q.total_cost_usd))
        return quotes

    async def route(self, symbol: str, side: str, size: float) -> Optional[RoutedPlan]:
        """Best split-venue execution plan, or None if no venue responds."""
        books = await self._books(symbol)
        if not books:
            return None
        plan = merge_route(books, symbol, side, size)
        venue_quotes = []
        for venue, ob in books.items():
            try:
                venue_quotes.append(estimate_cost(venue, symbol, side, size, ob))
            except ValueError:
                continue
        venue_quotes.sort(key=lambda q: (not q.fillable, q.total_cost_usd))
        return RoutedPlan(symbol=plan.symbol, side=plan.side, size=plan.size,
                          allocations=plan.allocations, cost=plan.cost,
                          venue_quotes=venue_quotes)
