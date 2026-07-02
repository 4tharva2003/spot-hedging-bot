"""Portfolio-level risk metrics: VaR, drawdown, correlation, hedge ratio."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm


def log_returns(prices: Sequence[float]) -> np.ndarray:
    arr = np.asarray(prices, dtype=float)
    return np.diff(np.log(arr))


def parametric_var(
    returns: np.ndarray, portfolio_value: float, confidence: float = 0.95, horizon: float = 1.0
) -> float:
    """Variance-covariance (Gaussian) VaR in currency units, positive number.

    `horizon` is expressed in units of the return sampling period.
    """
    if len(returns) < 2:
        return 0.0
    mu, sigma = float(np.mean(returns)), float(np.std(returns, ddof=1))
    z = norm.ppf(1 - confidence)
    var_return = -(mu * horizon + z * sigma * np.sqrt(horizon))
    return max(var_return, 0.0) * portfolio_value


def historical_var(
    returns: np.ndarray, portfolio_value: float, confidence: float = 0.95
) -> float:
    """Historical-simulation VaR in currency units, positive number."""
    if len(returns) < 2:
        return 0.0
    cutoff = float(np.percentile(returns, (1 - confidence) * 100))
    return max(-cutoff, 0.0) * portfolio_value


def max_drawdown(values: Sequence[float]) -> float:
    """Maximum peak-to-trough drawdown as a fraction (0.25 = -25%)."""
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2:
        return 0.0
    running_peak = np.maximum.accumulate(arr)
    drawdowns = (running_peak - arr) / running_peak
    return float(np.max(drawdowns))


def correlation_matrix(returns_by_symbol: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Pairwise correlation matrix from per-symbol return series."""
    min_len = min(len(r) for r in returns_by_symbol.values())
    aligned = {sym: r[-min_len:] for sym, r in returns_by_symbol.items()}
    return pd.DataFrame(aligned).corr()


@dataclass(frozen=True)
class HedgeRatio:
    beta: float          # cov(spot, perp) / var(perp) — units of perp per unit spot
    correlation: float
    r_squared: float


def hedge_ratio(spot_returns: np.ndarray, perp_returns: np.ndarray) -> HedgeRatio:
    """Minimum-variance hedge ratio between a spot asset and its perpetual.

    beta close to 1.0 (as expected for a perp on the same underlying) means a
    1:1 notional hedge; correlation confirms the hedge instrument tracks the
    exposure.
    """
    n = min(len(spot_returns), len(perp_returns))
    if n < 10:
        return HedgeRatio(beta=1.0, correlation=1.0, r_squared=1.0)
    s, p = spot_returns[-n:], perp_returns[-n:]
    var_p = float(np.var(p, ddof=1))
    if var_p == 0:
        return HedgeRatio(beta=1.0, correlation=1.0, r_squared=1.0)
    beta = float(np.cov(s, p, ddof=1)[0, 1]) / var_p
    corr = float(np.corrcoef(s, p)[0, 1])
    return HedgeRatio(beta=beta, correlation=corr, r_squared=corr**2)
