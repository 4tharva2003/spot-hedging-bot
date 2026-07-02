"""Bonus modules: ML vol forecasting, backtesting, advanced option
strategies, hedge effectiveness and compliance reporting."""

import time

import numpy as np
import pytest

from src.backtest.engine import BacktestConfig, backtest_delta_hedge, compare_modes
from src.ml import vol_forecast as vf
from src.risk import effectiveness
from tests.test_strategies import make_quote


# -- ML volatility forecasting ---------------------------------------------------

def synthetic_garch_returns(n=800, omega=1e-6, alpha=0.08, beta=0.90, seed=7):
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    sigma2 = omega / (1 - alpha - beta)
    for t in range(1, n):
        sigma2 = omega + alpha * r[t - 1] ** 2 + beta * sigma2
        r[t] = rng.normal(0, np.sqrt(sigma2))
    return r


def test_ewma_matches_constant_vol():
    # EWMA's effective window is ~33 samples at λ=0.94, so allow ~2σ leeway.
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 2000)
    assert vf.ewma_vol(r) == pytest.approx(0.01, rel=0.35)


def test_garch_fit_recovers_vol_scale():
    r = synthetic_garch_returns()
    true_uncond = np.sqrt(1e-6 / (1 - 0.08 - 0.90))
    forecast = vf.garch_forecast(r, horizon=24)
    # forecast should land in the right ballpark of the unconditional vol
    assert 0.4 * true_uncond < forecast < 2.5 * true_uncond


def test_regression_forecaster_positive_and_sane():
    r = synthetic_garch_returns(n=600, seed=3)
    pred = vf.regression_forecast(r, horizon=24)
    assert pred is not None and pred > 0
    rv = vf.realized_vol(r, 24)
    assert 0.2 * rv < pred < 5 * rv


def test_regression_forecaster_needs_history():
    assert vf.regression_forecast(np.random.default_rng(0).normal(0, 0.01, 80)) is None


def test_forecast_all_has_ensemble():
    r = synthetic_garch_returns(n=500, seed=11)
    out = vf.forecast_all(r)
    assert "ensemble" in out and "ewma" in out
    assert out["ensemble"].sigma_annual > 0


def test_hedge_timing_directions():
    now = vf.hedge_timing(0.90, 0.60)
    assert now.action == "hedge_now"
    wait = vf.hedge_timing(0.40, 0.60)
    assert wait.action == "can_wait"
    neutral = vf.hedge_timing(0.60, 0.60)
    assert neutral.action == "neutral"
    # instrument hints vs implied vol
    cheap = vf.hedge_timing(0.80, 0.60, implied_vol=0.60)
    assert "cheap" in cheap.instrument_hint
    rich = vf.hedge_timing(0.50, 0.60, implied_vol=0.70)
    assert "rich" in rich.instrument_hint


# -- backtesting framework ---------------------------------------------------------

def random_walk(n=500, start=60000.0, vol=0.01, seed=42):
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(rng.normal(0, vol, n)))


def test_backtest_threshold_reduces_variance():
    closes = random_walk()
    r = backtest_delta_hedge(closes, BacktestConfig(
        spot_units=1.0, mode="threshold", threshold_usd=2000.0))
    assert r.variance_reduction > 0.90       # tight band → near-full hedge
    assert r.n_rebalances >= 1
    assert r.total_costs > 0
    assert r.max_dd_hedged < r.max_dd_unhedged


def test_backtest_static_hedge_full_protection_one_trade():
    closes = random_walk(seed=5)
    r = backtest_delta_hedge(closes, BacktestConfig(spot_units=1.0, mode="static"))
    assert r.n_rebalances == 1               # hedged once at inception
    # beta=1 static hedge: equity is flat after inception (cost paid at t0)
    assert abs(r.hedged_pnl) < 1e-6
    assert r.total_costs > 0
    assert r.variance_reduction > 0.999


def test_backtest_costs_scale_with_rebalancing():
    closes = random_walk(seed=9)
    tight = backtest_delta_hedge(closes, BacktestConfig(
        spot_units=1.0, threshold_usd=500.0))
    loose = backtest_delta_hedge(closes, BacktestConfig(
        spot_units=1.0, threshold_usd=20000.0))
    assert tight.n_rebalances >= loose.n_rebalances


def test_compare_modes_returns_three():
    results = compare_modes(random_walk(200), 1.0, 5000.0)
    assert [r.config.mode for r in results] == ["threshold", "periodic", "static"]


# -- advanced option strategies ------------------------------------------------------

PUTS = [make_quote("put", 56000, -0.10, 150.0),
        make_quote("put", 58000, -0.25, 350.0),
        make_quote("put", 60000, -0.50, 900.0)]
CALLS = [make_quote("call", 60000, 0.50, 950.0),
         make_quote("call", 62000, 0.25, 400.0),
         make_quote("call", 64000, 0.10, 160.0)]


def test_straddle_same_strike_near_zero_delta():
    from src.hedging.strategies import build_straddle
    p = build_straddle("BTC", 1.0, PUTS, CALLS)
    assert p is not None and len(p.orders) == 2
    strikes = {o.meta["strike"] for o in p.orders}
    assert strikes == {60000}
    assert all(o.side == "long" for o in p.orders)
    assert abs(p.delta_impact) < 0.05        # put −0.5 + call +0.5


def test_butterfly_leg_structure():
    from src.hedging.strategies import build_butterfly
    p = build_butterfly("BTC", 1.0, CALLS)
    assert p is not None and len(p.orders) == 3
    sides = [(o.side, o.size, o.meta["strike"]) for o in p.orders]
    assert ("long", 1.0, 60000) in sides
    assert ("short", 2.0, 62000) in sides
    assert ("long", 1.0, 64000) in sides


def test_iron_condor_structure_and_credit():
    from src.hedging.strategies import build_iron_condor
    p = build_iron_condor("BTC", 1.0, PUTS, CALLS)
    assert p is not None and len(p.orders) == 4
    legs = {(o.side, o.meta["option_type"], o.meta["strike"]) for o in p.orders}
    assert ("short", "put", 58000) in legs
    assert ("long", "put", 56000) in legs
    assert ("short", "call", 62000) in legs
    assert ("long", "call", 64000) in legs
    assert "credit" in p.rationale


def test_iron_condor_requires_enough_strikes():
    from src.hedging.strategies import build_iron_condor
    assert build_iron_condor("BTC", 1.0, PUTS[:1], CALLS[:1]) is None


# -- hedge effectiveness ---------------------------------------------------------------

def test_effectiveness_full_hedge():
    prices = random_walk(300, seed=2)
    unhedged = 1.0 * prices
    hedged = np.full_like(prices, 0.02 * prices[0])  # ~flat residual book
    rep = effectiveness.compute(unhedged, hedged, costs_usd=50.0)
    assert rep.variance_reduction > 0.999
    assert rep.var_hedged_usd < rep.var_unhedged_usd
    assert rep.dd_hedged < rep.dd_unhedged
    assert rep.benefit_per_cost > 0


def test_effectiveness_no_hedge_is_zero():
    prices = random_walk(300, seed=4)
    unhedged = 1.0 * prices
    rep = effectiveness.compute(unhedged, unhedged.copy(), costs_usd=0.0)
    assert rep.variance_reduction == pytest.approx(0.0, abs=1e-9)
    assert rep.var_reduction_usd == pytest.approx(0.0, abs=1e-6)


# -- compliance reporting -----------------------------------------------------------------

def test_compliance_report_files(tmp_path):
    from src.compliance.reporting import build_report, write_files
    from src.hedging.engine import AssetRisk, RiskReport
    from src.portfolio.journal import TradeJournal
    from src.portfolio.models import Portfolio, Position
    from src.risk.metrics import HedgeRatio
    from src.risk.thresholds import RiskThresholds

    portfolio = Portfolio(tmp_path / "p.json")
    portfolio.add(Position(symbol="BTC/USDT", side="long", size=0.5,
                           entry_price=60000.0))
    risk = AssetRisk(
        asset="BTC", spot_price=61000.0, perp_price=60990.0, spot_units=0.5,
        perp_hedge_units=0.0, option_delta_units=0.0, option_gamma=0.0,
        option_theta=0.0, option_vega=0.0,
        hedge_ratio=HedgeRatio(1.0, 1.0, 1.0),
    )
    report = RiskReport(
        timestamp=time.time(), assets={"BTC": risk}, portfolio_value=30500.0,
        var_parametric=900.0, var_historical=800.0, max_drawdown=0.05,
        correlations=None,
    )
    journal = TradeJournal(tmp_path / "j.json")
    data = build_report(report, portfolio,
                        RiskThresholds(max_delta_usd=50_000.0), journal)

    assert data["positions"][0]["symbol"] == "BTC/USDT"
    assert data["exposures"]["BTC"]["within_limit"]
    assert "risk_disclosure" in data and len(data["risk_disclosure"]) > 100

    json_path, csv_path = write_files(data, tmp_path / "reports")
    assert json_path.exists() and csv_path.exists()
    csv_text = csv_path.read_text()
    assert "BTC/USDT" in csv_text and "entry_price" in csv_text
