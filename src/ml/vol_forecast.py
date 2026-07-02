"""ML-based volatility forecasting and optimal hedge timing.

Three complementary forecasters over log-return series:
  * EWMA (RiskMetrics, λ=0.94) — fast-reacting baseline
  * GARCH(1,1) fitted by maximum likelihood (scipy) — mean-reverting
    conditional volatility with multi-step forecasts
  * Ridge regression on realized-volatility features — a learned model that
    maps recent vol structure (short/medium/long realized vol, EWMA, last
    absolute return) to next-day realized vol

The ensemble mean feeds a hedge-timing signal: expanding vol → hedge now;
contracting vol → partial hedge can wait. Comparing the forecast with
Deribit implied vol also tells the user whether options are cheap or rich
relative to the model (instrument selection).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import minimize

logger = logging.getLogger(__name__)

HOURS_PER_YEAR = 24 * 365


@dataclass(frozen=True)
class VolForecast:
    method: str
    sigma_period: float     # per-period (e.g. hourly) vol forecast, decimal
    sigma_annual: float     # annualised, decimal (0.65 = 65%)


@dataclass(frozen=True)
class TimingSignal:
    action: str             # "hedge_now" | "neutral" | "can_wait"
    vol_ratio: float        # forecast / recent realized
    rationale: str
    instrument_hint: Optional[str] = None  # options cheap/rich vs model


def realized_vol(returns: np.ndarray, window: int) -> float:
    """Trailing realized vol (per period) over the last `window` returns."""
    tail = returns[-window:]
    if len(tail) < 2:
        return 0.0
    return float(np.std(tail, ddof=1))


def ewma_vol(returns: np.ndarray, lam: float = 0.94) -> float:
    """RiskMetrics EWMA volatility (per period)."""
    if len(returns) < 2:
        return 0.0
    sigma2 = float(np.var(returns[: min(20, len(returns))], ddof=1))
    for r in returns:
        sigma2 = lam * sigma2 + (1 - lam) * r * r
    return math.sqrt(sigma2)


# -- GARCH(1,1) ------------------------------------------------------------------


def _garch_nll(params: np.ndarray, r2: np.ndarray, sigma2_0: float) -> float:
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.9999:
        return 1e12
    sigma2 = sigma2_0
    nll = 0.0
    for x in r2:
        sigma2 = omega + alpha * x + beta * sigma2
        if sigma2 <= 0:
            return 1e12
        nll += math.log(sigma2) + x / sigma2
    return 0.5 * nll


def fit_garch11(returns: np.ndarray):
    """MLE fit of GARCH(1,1). Returns (omega, alpha, beta, last_sigma2)."""
    r = returns - np.mean(returns)
    r2 = r * r
    var = float(np.var(r, ddof=1))
    x0 = np.array([0.1 * var, 0.08, 0.90])
    res = minimize(
        _garch_nll, x0, args=(r2, var), method="Nelder-Mead",
        options={"maxiter": 2000, "xatol": 1e-10, "fatol": 1e-10},
    )
    omega, alpha, beta = res.x
    omega = max(float(omega), 1e-12)
    alpha = min(max(float(alpha), 0.0), 0.998)
    beta = min(max(float(beta), 0.0), 0.998 - alpha)
    sigma2 = var
    for x in r2:
        sigma2 = omega + alpha * x + beta * sigma2
    return omega, alpha, beta, sigma2


def garch_forecast(returns: np.ndarray, horizon: int = 24) -> float:
    """Average per-period vol over the next `horizon` periods (GARCH 1,1)."""
    omega, alpha, beta, sigma2 = fit_garch11(returns)
    persistence = alpha + beta
    lrv = omega / max(1 - persistence, 1e-6)  # long-run variance
    agg = 0.0
    for h in range(1, horizon + 1):
        agg += lrv + (persistence ** (h - 1)) * (sigma2 - lrv)
    return math.sqrt(max(agg / horizon, 0.0))


# -- learned model -----------------------------------------------------------------


def _build_features(returns: np.ndarray, target_window: int = 24):
    """Design matrix of realized-vol features → forward realized vol target."""
    n = len(returns)
    rows: List[List[float]] = []
    targets: List[float] = []
    start = 72
    for t in range(start, n - target_window):
        past = returns[:t]
        rows.append([
            realized_vol(past, 6),
            realized_vol(past, 24),
            realized_vol(past, 72),
            ewma_vol(past[-72:]),
            abs(float(past[-1])),
        ])
        targets.append(float(np.std(returns[t: t + target_window], ddof=1)))
    return np.array(rows), np.array(targets)


def regression_forecast(returns: np.ndarray, horizon: int = 24) -> Optional[float]:
    """Ridge regression on vol features; None if the series is too short."""
    if len(returns) < 72 + horizon + 30:
        return None
    X, y = _build_features(returns, horizon)
    if len(y) < 20:
        return None
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-12
    Xs = (X - mu) / sd
    Xs = np.hstack([np.ones((len(Xs), 1)), Xs])
    lam = 1e-3
    w = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ y)
    last = np.array([
        realized_vol(returns, 6),
        realized_vol(returns, 24),
        realized_vol(returns, 72),
        ewma_vol(returns[-72:]),
        abs(float(returns[-1])),
    ])
    pred = float(w[0] + ((last - mu) / sd) @ w[1:])
    return max(pred, 1e-6)


# -- ensemble & timing ---------------------------------------------------------------


def forecast_all(
    returns: np.ndarray, horizon: int = 24, periods_per_year: int = HOURS_PER_YEAR
) -> Dict[str, VolForecast]:
    """All available forecasts plus their ensemble mean, annualised."""
    ann = math.sqrt(periods_per_year)
    out: Dict[str, VolForecast] = {}

    e = ewma_vol(returns)
    out["ewma"] = VolForecast("EWMA (λ=0.94)", e, e * ann)
    try:
        g = garch_forecast(returns, horizon)
        out["garch"] = VolForecast("GARCH(1,1) MLE", g, g * ann)
    except Exception as err:  # noqa: BLE001 - optimisation can fail on odd data
        logger.warning("GARCH fit failed: %s", err)
    r = regression_forecast(returns, horizon)
    if r is not None:
        out["ml"] = VolForecast("Ridge regression (vol features)", r, r * ann)

    sigmas = [f.sigma_period for f in out.values()]
    mean = float(np.mean(sigmas))
    out["ensemble"] = VolForecast("Ensemble mean", mean, mean * ann)
    return out


def hedge_timing(
    forecast_annual: float,
    realized_annual: float,
    implied_vol: Optional[float] = None,
) -> TimingSignal:
    """Optimal hedge timing from the vol regime, plus instrument selection."""
    ratio = forecast_annual / realized_annual if realized_annual > 0 else 1.0
    if ratio > 1.15:
        action, why = "hedge_now", (
            f"Model expects volatility to expand ({realized_annual:.0%} → "
            f"{forecast_annual:.0%}). Hedge fully now, before protection "
            f"gets more expensive.")
    elif ratio < 0.85:
        action, why = "can_wait", (
            f"Model expects volatility to contract ({realized_annual:.0%} → "
            f"{forecast_annual:.0%}). A partial hedge is acceptable; full "
            f"hedging can wait for better levels.")
    else:
        action, why = "neutral", (
            f"Forecast ({forecast_annual:.0%}) is close to recent realized "
            f"({realized_annual:.0%}). Follow the standard threshold rules.")

    hint = None
    if implied_vol and implied_vol > 0:
        iv_ratio = forecast_annual / implied_vol
        if iv_ratio > 1.10:
            hint = (f"Options look cheap: model vol {forecast_annual:.0%} vs "
                    f"implied {implied_vol:.0%} — favour puts/collars.")
        elif iv_ratio < 0.90:
            hint = (f"Options look rich: implied {implied_vol:.0%} vs model "
                    f"{forecast_annual:.0%} — favour perp hedges (or sell "
                    f"premium via covered calls).")
    return TimingSignal(action=action, vol_ratio=ratio, rationale=why,
                        instrument_hint=hint)
