"""Chart generation for interactive Telegram analytics.

Every function returns a PNG image as ``io.BytesIO``, ready to send with
``reply_photo``. matplotlib runs headless (Agg backend).
"""

from __future__ import annotations

import io
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GREEN, RED, BLUE, GREY = "#2e7d32", "#c62828", "#1565c0", "#616161"


def _render(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    buf.name = "chart.png"
    return buf


def price_chart(asset: str, closes: np.ndarray, timeframe: str = "1h") -> io.BytesIO:
    """Close-price series with a simple moving average overlay."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(closes))
    ax.plot(x, closes, color=BLUE, lw=1.4, label=f"{asset}/USDT close")
    if len(closes) >= 24:
        sma = np.convolve(closes, np.ones(24) / 24, mode="valid")
        ax.plot(x[23:], sma, color=GREY, lw=1.0, ls="--", label="SMA-24")
    ax.set_title(f"{asset}/USDT — last {len(closes)} × {timeframe} candles")
    ax.set_ylabel("USD")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    return _render(fig)


def var_histogram(asset_label: str, returns: np.ndarray,
                  var_pct_95: float) -> io.BytesIO:
    """Return distribution with the 95% VaR cut-off marked."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(returns * 100, bins=50, color=BLUE, alpha=0.75)
    ax.axvline(-var_pct_95, color=RED, lw=2,
               label=f"95% VaR ≈ {var_pct_95:.2f}%")
    ax.set_title(f"{asset_label} — return distribution vs 95% VaR")
    ax.set_xlabel("return per period (%)")
    ax.set_ylabel("frequency")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    return _render(fig)


def correlation_heatmap(corr) -> io.BytesIO:
    """Correlation matrix heatmap (pandas DataFrame in, PNG out)."""
    syms = list(corr.columns)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdYlGn")
    ax.set_xticks(range(len(syms)), syms)
    ax.set_yticks(range(len(syms)), syms)
    for i in range(len(syms)):
        for j in range(len(syms)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}",
                    ha="center", va="center", fontsize=9)
    ax.set_title("Cross-asset return correlations")
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _render(fig)


def pnl_attribution_chart(breakdowns: Dict) -> io.BytesIO:
    """Stacked per-asset bars: spot vs perp vs option P&L vs hedge costs."""
    assets = sorted(breakdowns)
    cats = [("Spot", [breakdowns[a].spot_pnl for a in assets], BLUE),
            ("Perp hedge", [breakdowns[a].perp_pnl for a in assets], GREEN),
            ("Option hedge", [breakdowns[a].option_pnl for a in assets], "#7b1fa2"),
            ("Hedge costs", [-breakdowns[a].hedge_costs for a in assets], RED)]
    x = np.arange(len(assets))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (label, vals, color) in enumerate(cats):
        ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color)
    net = [breakdowns[a].net_pnl for a in assets]
    ax.scatter(x, net, color="black", zorder=5, label="Net P&L", marker="D")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(x, assets)
    ax.set_ylabel("USD")
    ax.set_title("P&L attribution by asset")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="best", fontsize=8)
    return _render(fig)


def backtest_chart(asset: str, result) -> io.BytesIO:
    """Equity curves: hedged vs unhedged book over the backtest window."""
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(9, 6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    x = np.arange(result.bars)
    ax.plot(x, result.unhedged_equity, color=RED, lw=1.3, label="Unhedged")
    ax.plot(x, result.hedged_equity, color=GREEN, lw=1.3,
            label=f"Hedged ({result.config.mode})")
    ax.set_title(
        f"{asset} delta-hedge backtest — variance reduction "
        f"{result.variance_reduction:.1%}, costs ${result.total_costs:,.0f}, "
        f"{result.n_rebalances} rebalances"
    )
    ax.set_ylabel("book value (USD)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)

    ax2.step(x, result.hedge_units_path, color=BLUE, lw=1.0, where="post")
    ax2.set_ylabel("hedge units")
    ax2.set_xlabel("bars")
    ax2.grid(alpha=0.3)
    return _render(fig)


def stress_chart(results: List) -> io.BytesIO:
    """Horizontal bars of scenario P&L (red loss / green gain)."""
    names = [r.scenario.name for r in results]
    pnls = [r.pnl_usd for r in results]
    colors = [GREEN if p >= 0 else RED for p in pnls]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(results) + 1.5))
    y = np.arange(len(results))
    ax.barh(y, pnls, color=colors, alpha=0.85)
    for i, (p, r) in enumerate(zip(pnls, results)):
        ax.text(p, i, f" ${p:,.0f} ({r.pnl_pct:+.1f}%)",
                va="center", ha="left" if p >= 0 else "right", fontsize=8)
    ax.set_yticks(y, names, fontsize=9)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("portfolio P&L (USD)")
    ax.set_title("Stress test — portfolio P&L by scenario")
    ax.grid(alpha=0.3, axis="x")
    ax.invert_yaxis()
    return _render(fig)
