"""Greeks are validated against standard Black-Scholes reference values."""

import math

import pytest

from src.risk.greeks import black_scholes_greeks, implied_volatility


def test_atm_call_reference_values():
    # S=100, K=100, T=1y, vol=20%, r=5% — textbook reference case.
    g = black_scholes_greeks(100, 100, 1.0, 0.20, 0.05, "call")
    assert g.price == pytest.approx(10.4506, abs=1e-3)
    assert g.delta == pytest.approx(0.6368, abs=1e-3)
    assert g.gamma == pytest.approx(0.01876, abs=1e-4)
    assert g.vega == pytest.approx(0.3752, abs=1e-3)          # per 1 vol pt
    assert g.theta == pytest.approx(-6.414 / 365, abs=1e-3)   # per day


def test_put_call_parity():
    call = black_scholes_greeks(50000, 52000, 0.25, 0.65, 0.05, "call")
    put = black_scholes_greeks(50000, 52000, 0.25, 0.65, 0.05, "put")
    parity = call.price - put.price - (50000 - 52000 * math.exp(-0.05 * 0.25))
    assert parity == pytest.approx(0.0, abs=1e-6)
    # delta(call) - delta(put) == 1 for European options
    assert call.delta - put.delta == pytest.approx(1.0, abs=1e-9)
    # gamma and vega identical for calls and puts
    assert call.gamma == pytest.approx(put.gamma)
    assert call.vega == pytest.approx(put.vega)


def test_put_delta_negative():
    g = black_scholes_greeks(60000, 60000, 0.1, 0.6, 0.0, "put")
    assert -1.0 < g.delta < 0.0


def test_expired_option_intrinsic():
    g = black_scholes_greeks(110, 100, 0.0, 0.5, 0.05, "call")
    assert g.price == pytest.approx(10.0)
    assert g.delta == 1.0
    assert g.gamma == g.vega == 0.0


def test_implied_vol_roundtrip():
    true_vol = 0.72
    price = black_scholes_greeks(45000, 46000, 0.2, true_vol, 0.03, "put").price
    recovered = implied_volatility(price, 45000, 46000, 0.2, 0.03, "put")
    assert recovered == pytest.approx(true_vol, abs=1e-4)
