"""Hedging effectiveness and cost-benefit analysis.

Compares the portfolio's *unhedged* value path (spot exposure only) with its
*hedged* path (net delta after perps/options) over the lookback window, and
weighs the risk reduction against the transaction costs actually paid
(from the trade journal).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import metrics


@dataclass(frozen=True)
class EffectivenessReport:
    variance_reduction: float    # 1 − var(hedged)/var(unhedged), fraction
    var_unhedged_usd: float      # 1-day 95% parametric VaR
    var_hedged_usd: float
    dd_unhedged: float           # max drawdown fraction over window
    dd_hedged: float
    costs_usd: float             # cumulative hedging costs (journal)
    exposure_unhedged: float     # current USD exposure of each book
    exposure_hedged: float

    @property
    def var_reduction_usd(self) -> float:
        return self.var_unhedged_usd - self.var_hedged_usd

    @property
    def benefit_per_cost(self) -> float:
        """USD of daily VaR removed per USD of hedging cost paid."""
        return self.var_reduction_usd / self.costs_usd if self.costs_usd > 0 else float("inf")


def compute(
    unhedged_values: np.ndarray,
    hedged_values: np.ndarray,
    costs_usd: float,
    horizon: float = 24.0,
) -> EffectivenessReport:
    """Effectiveness metrics from two value paths sampled at the same times.

    `horizon` converts per-bar VaR to 1-day (24 for hourly bars).
    """
    u = np.asarray(unhedged_values, dtype=float)
    h = np.asarray(hedged_values, dtype=float)
    du, dh = np.diff(u), np.diff(h)
    var_u_bar = float(np.var(du, ddof=1)) if len(du) > 1 else 0.0
    var_h_bar = float(np.var(dh, ddof=1)) if len(dh) > 1 else 0.0

    exp_u = float(abs(u[-1]))
    exp_h = float(abs(h[-1]))
    base = np.abs(u[:-1]).clip(min=1e-9)  # scale both by the gross book
    var95_u = metrics.parametric_var(du / base, exp_u, 0.95, horizon)
    var95_h = metrics.parametric_var(dh / base, exp_u, 0.95, horizon)

    # Drawdowns on equity paths anchored at the same initial capital, so the
    # hedged book (whose net-delta value is near zero) is compared fairly.
    equity_u = u
    equity_h = u[0] + (h - h[0])

    return EffectivenessReport(
        variance_reduction=(1.0 - var_h_bar / var_u_bar) if var_u_bar > 0 else 0.0,
        var_unhedged_usd=var95_u,
        var_hedged_usd=var95_h,
        dd_unhedged=metrics.max_drawdown(np.abs(equity_u)),
        dd_hedged=metrics.max_drawdown(np.abs(equity_h)),
        costs_usd=costs_usd,
        exposure_unhedged=exp_u,
        exposure_hedged=exp_h,
    )
