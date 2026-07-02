"""Hedging strategy construction.

Strategies:
  * ``perp``           — delta-neutral hedge with the perpetual future, sized
                         by the minimum-variance hedge ratio (beta) and routed
                         across venues for lowest execution cost.
  * ``protective_put`` — long ATM puts (negative delta + hard price floor).
  * ``covered_call``   — short OTM calls against long spot (premium income,
                         partial delta reduction).
  * ``collar``         — long put + short call, bracketing the position at low
                         or zero net premium.

Every order carries a :class:`CostEstimate` (slippage + fees) so hedging
decisions can weigh protection against transaction costs. Execution in this
demo is paper-traded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from ..execution.router import CostEstimate, RoutedPlan
from ..risk.metrics import HedgeRatio

# Deribit taker fee: 0.03% of underlying, capped at 12.5% of option premium.
DERIBIT_FEE_UNDERLYING = 0.0003
DERIBIT_FEE_CAP_OF_PREMIUM = 0.125


@dataclass(frozen=True)
class HedgeOrder:
    instrument: str        # e.g. "BTC/USDT:USDT" or "BTC-27MAR26-100000-P"
    kind: str              # "perp" | "option"
    side: str              # "long" | "short"
    size: float            # base units (perp) or contracts (option)
    est_price: float       # expected fill price (USD)
    venue: str = "okx"
    cost: Optional[CostEstimate] = None
    meta: dict = field(default_factory=dict)

    @property
    def notional(self) -> float:
        return abs(self.size) * self.est_price


@dataclass(frozen=True)
class HedgeProposal:
    strategy: str          # "perp" | "protective_put" | "covered_call" | "collar"
    label: str             # human-readable strategy name
    asset: str
    orders: List[HedgeOrder]
    delta_impact: float    # base-asset delta removed (negative = reduces long)
    rationale: str

    @property
    def est_cost_usd(self) -> float:
        return sum(o.cost.total_cost_usd for o in self.orders if o.cost)

    @property
    def total_notional(self) -> float:
        return sum(o.notional for o in self.orders)

    def summary(self) -> str:
        legs = " + ".join(f"{o.side} {o.size:g} {o.instrument}" for o in self.orders)
        return f"{self.label}: {legs}"


def _option_cost(quote, contracts: float, side: str) -> CostEstimate:
    """TCA for a Deribit option leg: half-spread slippage + taker fee."""
    mid = quote.mark_price_usd
    if side == "long":
        fill = quote.ask_usd or mid
        slip_per_unit = fill - mid
    else:
        fill = quote.bid_usd or mid
        slip_per_unit = mid - fill
    fee_per_contract = min(
        DERIBIT_FEE_UNDERLYING * quote.underlying_price,
        DERIBIT_FEE_CAP_OF_PREMIUM * max(fill, mid),
    )
    slippage_usd = slip_per_unit * contracts
    fee_usd = fee_per_contract * contracts
    return CostEstimate(
        venue="deribit",
        mid=mid,
        vwap=fill,
        slippage_bps=(slip_per_unit / mid * 1e4) if mid else 0.0,
        fee_bps=(fee_per_contract / mid * 1e4) if mid else 0.0,
        slippage_usd=slippage_usd,
        fee_usd=fee_usd,
        total_cost_usd=slippage_usd + fee_usd,
    )


# -- perpetual futures ---------------------------------------------------------


def build_perp_proposal(
    asset: str,
    net_delta_units: float,
    ratio: HedgeRatio,
    plan: Optional[RoutedPlan],
    perp_price: float,
    min_notional: float = 100.0,
) -> Optional[HedgeProposal]:
    """Delta-neutral hedge via the perpetual, sized by beta and smart-routed."""
    hedge_units = ratio.beta * net_delta_units
    if abs(hedge_units) * perp_price < min_notional:
        return None
    side = "short" if hedge_units > 0 else "long"
    est_price = plan.cost.vwap if plan else perp_price
    venue = plan.venues if plan else "okx"
    order = HedgeOrder(
        instrument=f"{asset}/USDT:USDT",
        kind="perp",
        side=side,
        size=abs(hedge_units),
        est_price=est_price,
        venue=venue,
        cost=plan.cost if plan else None,
        meta={"allocations": [
            {"venue": a.venue, "size": a.size, "vwap": a.vwap}
            for a in (plan.allocations if plan else [])
        ]},
    )
    return HedgeProposal(
        strategy="perp",
        label="Delta-neutral perp",
        asset=asset,
        orders=[order],
        delta_impact=-hedge_units,
        rationale=(
            f"{side.capitalize()} {abs(hedge_units):.4f} {asset} perp neutralises "
            f"{net_delta_units:+.4f} {asset} residual delta "
            f"(β={ratio.beta:.3f}, corr={ratio.correlation:.3f})"
            + (f"; routed via {venue}" if plan and len(plan.allocations) > 1 else "")
        ),
    )


# -- options -------------------------------------------------------------------


def build_protective_put(
    asset: str,
    net_delta_units: float,
    put_candidates: List,
    min_notional: float = 100.0,
) -> Optional[HedgeProposal]:
    """Long puts sized so contracts × |delta| offsets the long exposure."""
    if net_delta_units <= 0 or not put_candidates:
        return None
    best = min(put_candidates, key=lambda q: abs(abs(q.delta) - 0.5))
    if abs(best.delta) < 0.05:
        return None
    contracts = round(net_delta_units / abs(best.delta), 2)
    if contracts <= 0:
        return None
    cost = _option_cost(best, contracts, "long")
    if contracts * cost.vwap < min_notional and contracts < 0.1:
        return None
    order = HedgeOrder(
        instrument=best.instrument, kind="option", side="long",
        size=contracts, est_price=cost.vwap, venue="deribit", cost=cost,
        meta={"strike": best.strike, "expiry_ts": best.expiry_ts,
              "option_type": "put", "iv": best.mark_iv},
    )
    return HedgeProposal(
        strategy="protective_put",
        label="Protective put",
        asset=asset,
        orders=[order],
        delta_impact=contracts * best.delta,  # negative
        rationale=(
            f"{contracts:g}× {best.instrument} (Δ {best.delta:+.3f}, "
            f"IV {best.mark_iv:.0%}) offsets {net_delta_units:+.4f} {asset} "
            f"delta with a hard floor at ${best.strike:,.0f}; "
            f"premium ~${cost.vwap * contracts:,.2f}"
        ),
    )


def build_covered_call(
    asset: str,
    spot_units: float,
    call_candidates: List,
    min_notional: float = 100.0,
) -> Optional[HedgeProposal]:
    """Short OTM calls (Δ ≈ +0.30) 1:1 against long spot — premium income
    plus partial delta reduction; caps upside at the strike."""
    if spot_units <= 0 or not call_candidates:
        return None
    otm = [q for q in call_candidates if q.delta > 0.05]
    if not otm:
        return None
    best = min(otm, key=lambda q: abs(q.delta - 0.30))
    contracts = round(spot_units, 2)
    if contracts <= 0:
        return None
    cost = _option_cost(best, contracts, "short")
    premium = cost.vwap * contracts
    if premium < min_notional and contracts < 0.1:
        return None
    order = HedgeOrder(
        instrument=best.instrument, kind="option", side="short",
        size=contracts, est_price=cost.vwap, venue="deribit", cost=cost,
        meta={"strike": best.strike, "expiry_ts": best.expiry_ts,
              "option_type": "call", "iv": best.mark_iv},
    )
    return HedgeProposal(
        strategy="covered_call",
        label="Covered call",
        asset=asset,
        orders=[order],
        delta_impact=-contracts * best.delta,
        rationale=(
            f"Sell {contracts:g}× {best.instrument} (Δ {best.delta:+.3f}) against "
            f"{spot_units:g} {asset} spot: collect ~${premium:,.2f} premium, "
            f"reduce delta by {contracts * best.delta:.4f} {asset}; upside capped "
            f"at ${best.strike:,.0f}"
        ),
    )


# -- advanced multi-leg structures ------------------------------------------------


def _leg(quote, side: str, contracts: float) -> HedgeOrder:
    cost = _option_cost(quote, contracts, side)
    return HedgeOrder(
        instrument=quote.instrument, kind="option", side=side,
        size=contracts, est_price=cost.vwap, venue="deribit", cost=cost,
        meta={"strike": quote.strike, "expiry_ts": quote.expiry_ts,
              "option_type": quote.option_type, "iv": quote.mark_iv},
    )


def _net_premium(orders: List[HedgeOrder]) -> float:
    """Positive = debit paid, negative = credit received."""
    return sum((o.est_price * o.size) * (1 if o.side == "long" else -1)
               for o in orders)


def build_straddle(asset: str, contracts: float, puts: List, calls: List
                   ) -> Optional[HedgeProposal]:
    """Long ATM put + call at the same strike: profits from a large move in
    either direction — a volatility hedge ahead of uncertain events."""
    if contracts <= 0 or not puts or not calls:
        return None
    call = min(calls, key=lambda q: abs(q.delta - 0.5))
    put = next((q for q in puts if q.strike == call.strike), None)
    if put is None:
        put = min(puts, key=lambda q: abs(abs(q.delta) - 0.5))
    orders = [_leg(put, "long", contracts), _leg(call, "long", contracts)]
    premium = _net_premium(orders)
    delta = contracts * (put.delta + call.delta)
    return HedgeProposal(
        strategy="straddle", label="Long straddle", asset=asset, orders=orders,
        delta_impact=delta,
        rationale=(
            f"Long {contracts:g}× put+call @ ${call.strike:,.0f}: near-zero "
            f"delta ({delta:+.3f}), long gamma/vega — pays off on a large move "
            f"either way. Premium ${premium:,.2f}; breakevens ≈ "
            f"${call.strike - premium / contracts:,.0f} / "
            f"${call.strike + premium / contracts:,.0f}"
        ),
    )


def build_butterfly(asset: str, contracts: float, calls: List
                    ) -> Optional[HedgeProposal]:
    """Long call butterfly: long 1 lower + long 1 upper, short 2 middle.
    Cheap, defined-risk bet that price pins near the middle strike."""
    if contracts <= 0 or len(calls) < 3:
        return None
    by_strike = sorted(calls, key=lambda q: q.strike)
    spot = by_strike[0].underlying_price
    centre_i = min(range(len(by_strike)),
                   key=lambda i: abs(by_strike[i].strike - spot))
    # a butterfly needs a wing on each side — shift the body inward if the
    # nearest-to-spot strike sits at the edge of the available chain
    centre_i = min(max(centre_i, 1), len(by_strike) - 2)
    lo, mid, hi = by_strike[centre_i - 1], by_strike[centre_i], by_strike[centre_i + 1]
    orders = [
        _leg(lo, "long", contracts),
        _leg(mid, "short", 2 * contracts),
        _leg(hi, "long", contracts),
    ]
    premium = _net_premium(orders)
    max_payoff = (mid.strike - lo.strike) * contracts
    delta = contracts * (lo.delta - 2 * mid.delta + hi.delta)
    return HedgeProposal(
        strategy="butterfly", label="Call butterfly", asset=asset, orders=orders,
        delta_impact=delta,
        rationale=(
            f"1×{lo.strike:,.0f} / −2×{mid.strike:,.0f} / 1×{hi.strike:,.0f} "
            f"calls: max payoff ${max_payoff:,.2f} if {asset} pins near "
            f"${mid.strike:,.0f} at expiry; defined risk = net premium "
            f"${premium:,.2f}"
        ),
    )


def build_iron_condor(asset: str, contracts: float, puts: List, calls: List
                      ) -> Optional[HedgeProposal]:
    """Short OTM put spread + short OTM call spread: collect premium while
    price stays inside the short strikes; wings cap the maximum loss."""
    if contracts <= 0 or len(puts) < 2 or len(calls) < 2:
        return None
    short_put = min(puts, key=lambda q: abs(abs(q.delta) - 0.25))
    long_puts = [q for q in puts if q.strike < short_put.strike]
    short_call = min(calls, key=lambda q: abs(q.delta - 0.25))
    long_calls = [q for q in calls if q.strike > short_call.strike]
    if not long_puts or not long_calls or short_put.strike >= short_call.strike:
        return None
    long_put = min(long_puts, key=lambda q: abs(abs(q.delta) - 0.10))
    long_call = min(long_calls, key=lambda q: abs(q.delta - 0.10))
    orders = [
        _leg(short_put, "short", contracts),
        _leg(long_put, "long", contracts),
        _leg(short_call, "short", contracts),
        _leg(long_call, "long", contracts),
    ]
    credit = -_net_premium(orders)
    max_loss = max(short_put.strike - long_put.strike,
                   long_call.strike - short_call.strike) * contracts - credit
    delta = contracts * (
        -short_put.delta + long_put.delta - short_call.delta + long_call.delta)
    return HedgeProposal(
        strategy="iron_condor", label="Iron condor", asset=asset, orders=orders,
        delta_impact=delta,
        rationale=(
            f"Profit zone ${short_put.strike:,.0f}–${short_call.strike:,.0f} "
            f"(wings {long_put.strike:,.0f}/{long_call.strike:,.0f}): collect "
            f"~${credit:,.2f} credit if {asset} stays in range; max loss "
            f"capped at ~${max_loss:,.2f}"
        ),
    )


def build_collar(
    asset: str,
    net_delta_units: float,
    put_candidates: List,
    call_candidates: List,
    min_notional: float = 100.0,
) -> Optional[HedgeProposal]:
    """Long put + short call bracketing a long position; the call premium
    finances (part of) the put, so downside protection comes near zero cost."""
    if net_delta_units <= 0 or not put_candidates or not call_candidates:
        return None
    put = min(put_candidates, key=lambda q: abs(abs(q.delta) - 0.35))
    calls_otm = [q for q in call_candidates if q.delta > 0.05 and q.strike > put.strike]
    if not calls_otm or abs(put.delta) < 0.05:
        return None
    call = min(calls_otm, key=lambda q: abs(q.delta - 0.30))

    contracts = round(net_delta_units, 2)  # classic 1 collar per unit held
    if contracts <= 0:
        return None
    put_cost = _option_cost(put, contracts, "long")
    call_cost = _option_cost(call, contracts, "short")
    net_premium = put_cost.vwap * contracts - call_cost.vwap * contracts
    if contracts * put.underlying_price < min_notional:
        return None

    orders = [
        HedgeOrder(instrument=put.instrument, kind="option", side="long",
                   size=contracts, est_price=put_cost.vwap, venue="deribit",
                   cost=put_cost,
                   meta={"strike": put.strike, "expiry_ts": put.expiry_ts,
                         "option_type": "put", "iv": put.mark_iv, "group": "collar"}),
        HedgeOrder(instrument=call.instrument, kind="option", side="short",
                   size=contracts, est_price=call_cost.vwap, venue="deribit",
                   cost=call_cost,
                   meta={"strike": call.strike, "expiry_ts": call.expiry_ts,
                         "option_type": "call", "iv": call.mark_iv, "group": "collar"}),
    ]
    delta_impact = contracts * (put.delta - call.delta)  # both terms negative-ward
    return HedgeProposal(
        strategy="collar",
        label="Collar (put + call)",
        asset=asset,
        orders=orders,
        delta_impact=delta_impact,
        rationale=(
            f"Bracket {net_delta_units:g} {asset} between ${put.strike:,.0f} (put "
            f"floor) and ${call.strike:,.0f} (call cap); net premium "
            f"${net_premium:,.2f} ({'debit' if net_premium > 0 else 'credit'}), "
            f"delta reduced by {abs(delta_impact):.4f} {asset}"
        ),
    )
