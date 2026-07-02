import numpy as np
import pytest

from src.risk import metrics
from src.risk.thresholds import RiskThresholds, evaluate


def test_log_returns():
    r = metrics.log_returns([100, 110, 105])
    assert len(r) == 2
    assert r[0] == pytest.approx(np.log(1.1))


def test_parametric_var_positive_and_scales():
    rng = np.random.default_rng(42)
    returns = rng.normal(0, 0.02, 1000)
    var_1 = metrics.parametric_var(returns, 100_000, 0.95, horizon=1)
    var_4 = metrics.parametric_var(returns, 100_000, 0.95, horizon=4)
    assert var_1 > 0
    # sqrt-of-time scaling: 4x horizon ≈ 2x VaR (drift term is ~0 here)
    assert var_4 == pytest.approx(2 * var_1, rel=0.05)
    # ~2% daily vol at 95% → roughly 3.3% of value
    assert 2500 < var_1 < 4500


def test_historical_var_matches_percentile():
    returns = np.array([-0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.01, -0.03, 0.0, 0.015] * 20)
    var = metrics.historical_var(returns, 10_000, 0.95)
    assert var > 0
    assert var == pytest.approx(-np.percentile(returns, 5) * 10_000)


def test_max_drawdown():
    assert metrics.max_drawdown([100, 120, 90, 110, 80]) == pytest.approx(1 - 80 / 120)
    assert metrics.max_drawdown([1, 2, 3, 4]) == 0.0


def test_hedge_ratio_perfect_hedge():
    rng = np.random.default_rng(7)
    perp = rng.normal(0, 0.01, 500)
    ratio = metrics.hedge_ratio(perp.copy(), perp)
    assert ratio.beta == pytest.approx(1.0)
    assert ratio.correlation == pytest.approx(1.0)


def test_hedge_ratio_scaled_beta():
    rng = np.random.default_rng(7)
    perp = rng.normal(0, 0.01, 500)
    spot = 0.8 * perp + rng.normal(0, 0.0005, 500)
    ratio = metrics.hedge_ratio(spot, perp)
    assert ratio.beta == pytest.approx(0.8, abs=0.02)
    assert ratio.correlation > 0.98


def test_correlation_matrix_alignment():
    corr = metrics.correlation_matrix({
        "BTC": np.array([0.01, -0.02, 0.005, 0.01]),
        "ETH": np.array([0.02, -0.01, 0.01, 0.015, 0.01]),  # longer series is trimmed
    })
    assert corr.shape == (2, 2)
    assert corr.loc["BTC", "BTC"] == pytest.approx(1.0)


def test_threshold_breaches():
    thresholds = RiskThresholds(max_delta_usd=5000, max_var_pct=3.0)
    breaches = evaluate(
        thresholds,
        net_delta_usd_by_asset={"BTC": 12_000, "ETH": -1_000},
        var_usd=4_000,
        portfolio_value=100_000,
    )
    metrics_hit = {b.metric for b in breaches}
    assert metrics_hit == {"delta", "var"}
    delta_breach = next(b for b in breaches if b.metric == "delta")
    assert delta_breach.asset == "BTC"


def test_no_breach_when_within_limits():
    thresholds = RiskThresholds(max_delta_usd=5000, max_var_pct=10.0)
    assert evaluate(thresholds, {"BTC": 1000}, 500, 100_000) == []
