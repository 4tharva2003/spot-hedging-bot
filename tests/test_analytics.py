"""Stress testing, P&L attribution, trade journal and custom alerts."""

import time

import pytest

from src.portfolio.journal import HedgeRecord, TradeJournal
from src.portfolio.models import Position
from src.risk import attribution
from src.risk.alerts import AlertStore, CustomAlert, parse_alert
from src.risk.stress import Scenario, stress_portfolio


# -- stress testing --------------------------------------------------------------

SPOT_BTC = Position(symbol="BTC/USDT", side="long", size=1.0, entry_price=60000.0)
PERP_HEDGE = Position(symbol="BTC/USDT:USDT", side="short", size=1.0,
                      entry_price=60000.0, kind="perp_hedge")
PUT_HEDGE = Position(
    symbol="BTC-TEST-60000-P", side="long", size=1.0, entry_price=2000.0,
    kind="option_hedge",
    meta={"strike": 60000.0, "expiry_ts": time.time() + 30 * 86400,
          "option_type": "put", "iv": 0.6},
)
PRICES = {"BTC": 60000.0}
CRASH = [Scenario("crash", -0.20, 0.5)]
RALLY = [Scenario("rally", 0.20, 0.0)]


def test_stress_unhedged_long_loses_in_crash():
    res = stress_portfolio([SPOT_BTC], PRICES, scenarios=CRASH)[0]
    assert res.pnl_usd == pytest.approx(-12000.0)
    assert res.pnl_pct == pytest.approx(-20.0)


def test_stress_perp_hedged_book_is_flat():
    res = stress_portfolio([SPOT_BTC, PERP_HEDGE], PRICES, scenarios=CRASH)[0]
    assert res.pnl_usd == pytest.approx(0.0, abs=1e-6)


def test_stress_put_hedge_cushions_crash_via_convexity():
    unhedged = stress_portfolio([SPOT_BTC], PRICES, scenarios=CRASH)[0]
    hedged = stress_portfolio([SPOT_BTC, PUT_HEDGE], PRICES, scenarios=CRASH)[0]
    # The put gains in a crash (higher intrinsic + vol), cushioning the loss.
    assert hedged.pnl_usd > unhedged.pnl_usd
    assert hedged.pnl_usd > -12000 * 0.6  # protects a meaningful chunk


def test_stress_put_keeps_most_upside_in_rally():
    hedged = stress_portfolio([SPOT_BTC, PUT_HEDGE], PRICES, scenarios=RALLY)[0]
    # Put loses at most its (remaining) value; spot gains 12k.
    assert 12000 * 0.7 < hedged.pnl_usd < 12000


def test_stress_short_position_gains_in_crash():
    short = Position(symbol="BTC/USDT", side="short", size=1.0, entry_price=60000.0)
    res = stress_portfolio([short], PRICES, scenarios=CRASH)[0]
    assert res.pnl_usd == pytest.approx(12000.0)


# -- P&L attribution --------------------------------------------------------------

def test_position_pnl_signs():
    long_pos = Position(symbol="BTC/USDT", side="long", size=2.0, entry_price=100.0)
    short_pos = Position(symbol="BTC/USDT", side="short", size=2.0, entry_price=100.0)
    assert attribution.position_pnl(long_pos, 110.0) == pytest.approx(20.0)
    assert attribution.position_pnl(short_pos, 110.0) == pytest.approx(-20.0)
    assert attribution.position_pnl(short_pos, 90.0) == pytest.approx(20.0)


def test_attribution_decomposition():
    spot = Position(symbol="BTC/USDT", side="long", size=1.0, entry_price=60000.0)
    perp = Position(symbol="BTC/USDT:USDT", side="short", size=1.0,
                    entry_price=61000.0, kind="perp_hedge")
    # price dropped to 58000: spot −2000, short perp +3000
    pairs = [(spot, 58000.0), (perp, 58000.0)]
    out = attribution.attribute(pairs, {"BTC": 50.0})
    b = out["BTC"]
    assert b.spot_pnl == pytest.approx(-2000.0)
    assert b.perp_pnl == pytest.approx(3000.0)
    assert b.hedge_costs == pytest.approx(50.0)
    assert b.hedge_pnl == pytest.approx(2950.0)
    assert b.net_pnl == pytest.approx(950.0)
    total = attribution.totals(out)
    assert total.net_pnl == pytest.approx(950.0)


# -- trade journal -----------------------------------------------------------------

def make_record(asset="BTC", ts=None, cost=(5.0, 10.0), notional_price=60000.0):
    return HedgeRecord(
        asset=asset, instrument=f"{asset}/USDT:USDT", kind="perp", side="short",
        size=0.5, fill_price=notional_price, strategy="perp", venue="binance",
        slippage_usd=cost[0], fee_usd=cost[1], ts=ts or time.time(),
    )


def test_journal_persistence_roundtrip(tmp_path):
    j = TradeJournal(tmp_path / "j.json")
    j.record(make_record())
    j2 = TradeJournal(tmp_path / "j.json")
    assert len(j2.query()) == 1
    assert j2.query()[0].cost_usd == pytest.approx(15.0)


def test_journal_query_filters(tmp_path):
    j = TradeJournal(tmp_path / "j.json")
    old = time.time() - 10 * 86400
    j.record(make_record("BTC", ts=old))
    j.record(make_record("BTC"))
    j.record(make_record("ETH"))
    assert len(j.query("BTC")) == 2
    assert len(j.query("BTC", since_ts=time.time() - 86400)) == 1
    assert len(j.query(since_ts=time.time() - 86400)) == 2


def test_journal_summary_and_costs(tmp_path):
    j = TradeJournal(tmp_path / "j.json")
    j.record(make_record("BTC", cost=(5.0, 10.0)))
    j.record(make_record("BTC", cost=(2.0, 3.0)))
    s = j.summary("BTC")
    assert s.count == 2
    assert s.total_cost == pytest.approx(20.0)
    assert s.total_notional == pytest.approx(2 * 0.5 * 60000.0)
    assert j.costs_by_asset() == {"BTC": pytest.approx(20.0)}


# -- custom alerts ------------------------------------------------------------------

class FakeAssetRisk:
    def __init__(self, spot_price, net_delta_usd):
        self.spot_price = spot_price
        self.net_delta_usd = net_delta_usd


class FakeReport:
    def __init__(self, assets, var_pct):
        self.assets = assets
        self.var_pct = var_pct


def test_parse_alert_variants():
    a = parse_alert(1, ["BTC", "price", ">", "65000"])
    assert (a.asset, a.metric, a.op, a.value) == ("BTC", "price", ">", 65000.0)
    b = parse_alert(1, ["eth", "delta", ">12000"])
    assert (b.asset, b.op, b.value) == ("ETH", ">", 12000.0)
    c = parse_alert(1, ["whatever", "var", "<", "3"])
    assert c.asset == "PORTFOLIO"
    with pytest.raises(ValueError):
        parse_alert(1, ["BTC", "banana", ">", "1"])


def test_alert_check_fires_once(tmp_path):
    store = AlertStore(tmp_path / "a.json")
    store.add(CustomAlert(chat_id=1, asset="BTC", metric="price", op=">", value=64000))
    store.add(CustomAlert(chat_id=1, asset="BTC", metric="delta", op=">", value=99999))
    report = FakeReport({"BTC": FakeAssetRisk(65000.0, 5000.0)}, var_pct=2.0)
    fired = store.check(report)
    assert len(fired) == 1
    assert fired[0][0].metric == "price"
    assert fired[0][1] == pytest.approx(65000.0)
    # one-shot: removed after firing, second check fires nothing
    assert store.check(report) == []
    assert len(store.alerts) == 1  # the delta alert remains armed
