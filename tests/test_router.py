"""Smart order routing, slippage estimation and TCA (pure functions)."""

import pytest

from src.execution.router import estimate_cost, merge_route, walk_book


BOOK_A = {  # tight, shallow
    "bids": [[100.0, 1.0], [99.5, 2.0], [99.0, 5.0]],
    "asks": [[100.2, 1.0], [100.7, 2.0], [101.2, 5.0]],
}
BOOK_B = {  # wider top, much deeper second level
    "bids": [[99.9, 0.5], [99.8, 10.0]],
    "asks": [[100.3, 0.5], [100.4, 10.0]],
}


def test_walk_book_single_level():
    vwap, filled = walk_book([(100.0, 5.0)], 2.0)
    assert vwap == 100.0
    assert filled == 2.0


def test_walk_book_multi_level_vwap():
    vwap, filled = walk_book([(100.0, 1.0), (101.0, 1.0)], 2.0)
    assert filled == 2.0
    assert vwap == pytest.approx(100.5)


def test_walk_book_insufficient_depth():
    vwap, filled = walk_book([(100.0, 1.0)], 5.0)
    assert filled == 1.0
    assert vwap == 100.0


def test_estimate_cost_buy_slippage_and_fees():
    # Buy 3.0: fills 1.0@100.2 + 2.0@100.7 → vwap 100.5333, mid = 100.1
    c = estimate_cost("binance", "BTC/USDT:USDT", "buy", 3.0, BOOK_A)
    assert c.vwap == pytest.approx((100.2 + 2 * 100.7) / 3)
    assert c.mid == pytest.approx(100.1)
    assert c.slippage_usd == pytest.approx((c.vwap - c.mid) * 3.0)
    assert c.fee_bps == 4.5  # binance perp taker
    assert c.fee_usd == pytest.approx(c.vwap * 3.0 * 4.5 / 1e4)
    assert c.total_cost_usd == pytest.approx(c.slippage_usd + c.fee_usd)
    assert c.fillable


def test_estimate_cost_sell_uses_bids():
    c = estimate_cost("okx", "BTC/USDT", "sell", 2.0, BOOK_A)
    assert c.vwap == pytest.approx((100.0 + 99.5) / 2)
    assert c.slippage_usd > 0
    assert c.fee_bps == 10.0  # spot taker


def test_estimate_cost_unfillable_flag():
    c = estimate_cost("okx", "BTC/USDT", "buy", 100.0, BOOK_A)
    assert not c.fillable


def test_merge_route_prefers_cheaper_venue():
    # Buying 1.0 with equal fees: A's ask 100.2 beats B's 100.3.
    plan = merge_route({"okx": BOOK_A, "bybit": BOOK_B}, "BTC/USDT", "buy", 1.0)
    assert len(plan.allocations) == 1
    assert plan.allocations[0].venue == "okx"
    assert plan.cost.fillable


def test_merge_route_splits_across_venues():
    # Buying 5.0 must consume A's 100.2 + B's 100.3/100.4 before A's 100.7+
    plan = merge_route({"okx": BOOK_A, "bybit": BOOK_B}, "BTC/USDT", "buy", 5.0)
    venues = {a.venue for a in plan.allocations}
    assert venues == {"okx", "bybit"}
    assert sum(a.size for a in plan.allocations) == pytest.approx(5.0)
    # Split plan must beat the best single venue for the same size.
    single = estimate_cost("okx", "BTC/USDT", "buy", 5.0, BOOK_A)
    assert plan.cost.vwap < single.vwap


def test_merge_route_fee_adjusted_ordering():
    # Same raw price on both venues, but perp fees differ:
    # binance 4.5bps < kucoin 6bps → binance should fill first.
    book = {"bids": [[99.9, 5.0]], "asks": [[100.0, 5.0]]}
    plan = merge_route({"kucoin": book, "binance": book}, "BTC/USDT:USDT", "buy", 4.0)
    assert plan.allocations[0].venue == "binance"
