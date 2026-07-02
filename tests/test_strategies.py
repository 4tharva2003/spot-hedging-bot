"""Hedging strategy construction: sizing, delta impact, costs."""

import time

import pytest

from src.exchanges.deribit_client import OptionQuote
from src.hedging.strategies import (
    build_collar,
    build_covered_call,
    build_perp_proposal,
    build_protective_put,
)
from src.risk.metrics import HedgeRatio


RATIO = HedgeRatio(beta=0.95, correlation=0.999, r_squared=0.998)
EXPIRY = time.time() + 30 * 86400


def make_quote(option_type: str, strike: float, delta: float, mark: float = 900.0):
    return OptionQuote(
        instrument=f"BTC-TEST-{int(strike)}-{'P' if option_type == 'put' else 'C'}",
        option_type=option_type,
        strike=strike,
        expiry_ts=EXPIRY,
        underlying_price=60000.0,
        mark_price_usd=mark,
        bid_usd=mark * 0.97,
        ask_usd=mark * 1.03,
        mark_iv=0.55,
        delta=delta,
        gamma=0.00002,
        theta=-25.0,
        vega=45.0,
    )


PUTS = [make_quote("put", 60000, -0.50), make_quote("put", 58000, -0.35, 600.0)]
CALLS = [make_quote("call", 62000, 0.42, 800.0), make_quote("call", 64000, 0.30, 500.0)]


def test_perp_proposal_beta_sizing():
    p = build_perp_proposal("BTC", net_delta_units=1.0, ratio=RATIO,
                            plan=None, perp_price=60000.0)
    assert p is not None
    order = p.orders[0]
    assert order.side == "short"
    assert order.size == pytest.approx(0.95)  # beta * delta
    assert p.delta_impact == pytest.approx(-0.95)


def test_perp_proposal_short_exposure_buys():
    p = build_perp_proposal("BTC", net_delta_units=-0.5, ratio=RATIO,
                            plan=None, perp_price=60000.0)
    assert p.orders[0].side == "long"


def test_perp_proposal_respects_min_notional():
    p = build_perp_proposal("BTC", net_delta_units=0.0001, ratio=RATIO,
                            plan=None, perp_price=60000.0, min_notional=100.0)
    assert p is None


def test_protective_put_sizing_and_cost():
    p = build_protective_put("BTC", net_delta_units=1.0, put_candidates=PUTS)
    assert p is not None
    order = p.orders[0]
    # picks the delta closest to -0.5 → contracts = 1.0 / 0.5 = 2.0
    assert order.size == pytest.approx(2.0)
    assert order.side == "long"
    assert p.delta_impact == pytest.approx(-1.0, abs=0.01)
    # buying pays the ask → positive slippage vs mark, plus fees
    assert order.cost.slippage_usd > 0
    assert order.cost.fee_usd > 0


def test_protective_put_rejects_short_exposure():
    assert build_protective_put("BTC", -1.0, PUTS) is None


def test_covered_call_one_contract_per_unit():
    p = build_covered_call("BTC", spot_units=2.0, call_candidates=CALLS)
    assert p is not None
    order = p.orders[0]
    assert order.side == "short"
    assert order.size == pytest.approx(2.0)
    # picks delta closest to +0.30 → the 64000 strike
    assert order.meta["strike"] == 64000
    assert p.delta_impact == pytest.approx(-0.60)


def test_collar_brackets_position():
    p = build_collar("BTC", net_delta_units=1.5, put_candidates=PUTS,
                     call_candidates=CALLS)
    assert p is not None
    assert len(p.orders) == 2
    put_leg = next(o for o in p.orders if o.meta["option_type"] == "put")
    call_leg = next(o for o in p.orders if o.meta["option_type"] == "call")
    assert put_leg.side == "long" and call_leg.side == "short"
    assert call_leg.meta["strike"] > put_leg.meta["strike"]
    assert put_leg.size == call_leg.size == pytest.approx(1.5)
    assert p.delta_impact < 0  # reduces long delta


def test_collar_requires_long_exposure():
    assert build_collar("BTC", -1.0, PUTS, CALLS) is None
