"""End-to-end demo of the risk engine without Telegram.

Run: python demo.py
Builds a sample portfolio, pulls live market data from OKX/Bybit/Deribit
(public endpoints, no keys), prints the full risk report, and shows the
hedge orders the engine would propose. Useful as a smoke test and for
demonstrating the analytics on their own.
"""

import asyncio
import sys
import tempfile
from pathlib import Path

from src.exchanges.manager import ExchangeManager
from src.hedging.engine import RiskEngine
from src.portfolio.models import Portfolio, Position
from src.risk.thresholds import RiskThresholds, ThresholdStore


async def run() -> None:
    tmp = Path(tempfile.mkdtemp())
    portfolio = Portfolio(tmp / "portfolio.json")
    portfolio.add(Position(symbol="BTC/USDT", side="long", size=0.5, entry_price=0.0))
    portfolio.add(Position(symbol="ETH/USDT", side="long", size=5.0, entry_price=0.0))

    exchanges = ExchangeManager()
    thresholds = ThresholdStore(tmp / "thresholds.json",
                                RiskThresholds(max_delta_usd=5_000, max_var_pct=3.0))
    engine = RiskEngine(portfolio, exchanges, thresholds)

    try:
        print("Fetching live market data (OKX / Bybit / Deribit)...\n")
        report = await engine.snapshot()

        for asset, r in report.assets.items():
            print(f"=== {asset} ===")
            print(f"  spot price        : ${r.spot_price:,.2f}")
            print(f"  perp price        : ${r.perp_price:,.2f}")
            print(f"  net delta         : {r.net_delta_units:+.4f} {asset} "
                  f"(${r.net_delta_usd:,.2f})")
            print(f"  hedge ratio beta  : {r.hedge_ratio.beta:.4f}")
            print(f"  spot/perp corr    : {r.hedge_ratio.correlation:.4f}\n")

        print("=== Portfolio ===")
        print(f"  gross notional    : ${report.portfolio_value:,.2f}")
        print(f"  VaR 95% 1d (param): ${report.var_parametric:,.2f} ({report.var_pct:.2f}%)")
        print(f"  VaR 95% 1d (hist) : ${report.var_historical:,.2f}")
        print(f"  max drawdown      : {report.max_drawdown:.2%}")
        if report.correlations is not None:
            print(f"\n  correlation matrix:\n{report.correlations.round(4)}")

        print(f"\n=== Threshold breaches ({len(report.breaches)}) ===")
        for b in report.breaches:
            print(f"  ! {b.message}")

        proposals = await engine.propose_hedges(report)
        print(f"\n=== Proposed hedges ({len(proposals)}) ===")
        for p in proposals:
            print(f"  [{p.label}] delta impact {p.delta_impact:+.4f} {p.asset}")
            for o in p.orders:
                print(f"    -> {o.side.upper()} {o.size:g} {o.instrument} "
                      f"@ ~${o.est_price:,.2f} via {o.venue}")
                if o.cost:
                    print(f"       cost: slippage ${o.cost.slippage_usd:,.2f} "
                          f"({o.cost.slippage_bps:.2f} bps) + fees ${o.cost.fee_usd:,.2f} "
                          f"= ${o.cost.total_cost_usd:,.2f}")
                allocs = o.meta.get("allocations") or []
                if len(allocs) > 1:
                    route = " + ".join(f"{a['venue']} {a['size']:.4f}" for a in allocs)
                    print(f"       route: {route}")
            print(f"     {p.rationale}")
    finally:
        await exchanges.close()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(run())
