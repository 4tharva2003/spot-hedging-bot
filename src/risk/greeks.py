"""Black-Scholes option pricing and Greeks.

Crypto options (Deribit-style) are European and quoted on a non-dividend
underlying, so the plain Black-Scholes model applies. Theta is returned per
calendar day; vega per 1 volatility point (1%).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import norm

DAYS_PER_YEAR = 365.0


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    theta: float   # per calendar day
    vega: float    # per 1 vol point (1%)


def _d1_d2(spot: float, strike: float, t: float, vol: float, rate: float):
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol**2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    return d1, d2


def black_scholes_greeks(
    spot: float,
    strike: float,
    t_years: float,
    vol: float,
    rate: float = 0.0,
    option_type: str = "call",
) -> Greeks:
    """Full Greeks for a European option.

    Args:
        spot: underlying price
        strike: strike price
        t_years: time to expiry in years
        vol: implied volatility as a decimal (0.65 = 65%)
        rate: annualised risk-free rate
        option_type: "call" or "put"
    """
    if t_years <= 0 or vol <= 0 or spot <= 0 or strike <= 0:
        # Expired / degenerate option: intrinsic value only.
        intrinsic = max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)
        delta = 0.0
        if option_type == "call" and spot > strike:
            delta = 1.0
        elif option_type == "put" and spot < strike:
            delta = -1.0
        return Greeks(price=intrinsic, delta=delta, gamma=0.0, theta=0.0, vega=0.0)

    d1, d2 = _d1_d2(spot, strike, t_years, vol, rate)
    pdf_d1 = norm.pdf(d1)
    discount = math.exp(-rate * t_years)

    gamma = pdf_d1 / (spot * vol * math.sqrt(t_years))
    vega = spot * pdf_d1 * math.sqrt(t_years) / 100.0

    if option_type == "call":
        price = spot * norm.cdf(d1) - strike * discount * norm.cdf(d2)
        delta = norm.cdf(d1)
        theta_annual = (
            -(spot * pdf_d1 * vol) / (2 * math.sqrt(t_years))
            - rate * strike * discount * norm.cdf(d2)
        )
    elif option_type == "put":
        price = strike * discount * norm.cdf(-d2) - spot * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1.0
        theta_annual = (
            -(spot * pdf_d1 * vol) / (2 * math.sqrt(t_years))
            + rate * strike * discount * norm.cdf(-d2)
        )
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    return Greeks(
        price=price,
        delta=delta,
        gamma=gamma,
        theta=theta_annual / DAYS_PER_YEAR,
        vega=vega,
    )


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    t_years: float,
    rate: float = 0.0,
    option_type: str = "call",
    tol: float = 1e-6,
    max_iter: int = 100,
) -> float:
    """Solve for implied vol with Newton-Raphson, bisection fallback."""
    vol = 0.8  # sensible starting point for crypto
    for _ in range(max_iter):
        g = black_scholes_greeks(spot, strike, t_years, vol, rate, option_type)
        vega_per_unit = g.vega * 100.0
        diff = g.price - market_price
        if abs(diff) < tol:
            return vol
        if vega_per_unit < 1e-10:
            break
        vol = max(vol - diff / vega_per_unit, 1e-4)

    # Bisection fallback for hard-to-converge corners.
    lo, hi = 1e-4, 5.0
    for _ in range(200):
        mid = (lo + hi) / 2
        price = black_scholes_greeks(spot, strike, t_years, mid, rate, option_type).price
        if abs(price - market_price) < tol:
            return mid
        if price > market_price:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2
