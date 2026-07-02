## Copyright (c) 2026 Atharva. All rights reserved.
## No permission is granted to use, copy, modify, or distribute this code without written consent.

# Spot Exposure Hedging Bot

A risk management system that monitors the directional risk of cryptocurrency
spot positions and hedges it automatically with **perpetual futures** or
**options**, controlled end-to-end through an interactive **Telegram bot**.

Market data comes from free public endpoints on **OKX**, **Bybit** (spot and
perpetuals, via `ccxt`) and **Deribit** (options chain with Greeks and implied
vol). Hedge execution is **paper-traded** — simulated fills at the live mark
price — so the full workflow runs without API keys or funds.

## Features

**Risk analytics (real time)**
- Black-Scholes **delta, gamma, theta, vega** for options-based hedges,
  recomputed on live spot each monitor cycle (validated against Deribit's
  exchange-computed Greeks); implied-vol solver included
- **Portfolio-level Greeks** aggregated across all positions and hedges
- Minimum-variance **hedge ratio** (beta) and **spot–perp correlation** for
  perpetual-based hedging; cross-asset **correlation matrix**
- Portfolio **VaR** (parametric and historical, 95% 1-day) and **maximum
  drawdown**
- **Stress testing** under standard shock scenarios (crash −30% + vol ×2,
  sell-offs, rallies, vol spikes) with full option repricing so gamma/vega
  convexity is captured
- **Real-time P&L attribution**: spot vs perp-hedge vs option-hedge P&L,
  net of cumulative hedging costs from the trade journal
- Configurable **risk thresholds** (net delta USD per asset, VaR % of
  notional) plus **custom one-shot alerts** (price/delta/VaR rules)

**Hedging strategies**
- **Delta-neutral perp hedge** — beta-sized short/long on the perpetual
- **Protective puts** — ATM Deribit puts sized by option delta (hard floor)
- **Covered calls** — short OTM calls (Δ≈0.30) against long spot for premium
- **Collars** — long put + short call bracketing the position near zero cost
- **Dynamic hedging** — existing hedges are rebalanced automatically when
  residual delta drifts outside a configurable band
- Manual and automated modes; in auto mode, trades above a configurable
  notional (`large_trade`) still require one-tap user confirmation

**Execution logic**
- **Smart order routing**: live order books from all venues are merged
  (fee-adjusted) and greedily filled, producing a cost-minimising plan that
  can split one hedge across venues
- **Slippage estimation & TCA**: every proposal carries a cost breakdown —
  order-book walk VWAP vs mid (slippage, bps) plus venue taker fees; option
  legs include half-spread and Deribit fee caps
- **Partial & gradual execution**: "Hedge 50%" and "TWAP ×4" buttons split
  the order over size or time to minimise market impact

**Interactive reporting & analytics (Telegram)**
- Risk monitoring service controlled in-chat:
  `/monitor_risk BTC 0.5 5000` (per-asset thresholds), `/monitoring on|off|status`
- Hedging service commands: `/auto_hedge <strategy> <threshold>`,
  `/hedge_status <asset>` (live hedge book, P&L, coverage),
  `/hedge_history <asset> <timeframe>` (past executions + cost analysis from
  the persistent trade journal), `/hedge_now <asset> <size>` (manual trigger,
  smart-routed)
- On-demand reports: `/pnl` (attribution), `/stress`, `/portfolio`
- **Charts as images**: `/chart price|var|corr|pnl|stress` — price series,
  VaR histogram, correlation heatmap, P&L attribution bars, stress-test bars
- **Periodic risk summaries** pushed to subscribers (`/summary 6` = every 6h)
- **Custom alerts**: `/alert BTC price > 65000`, `/alert ETH delta > 12000`,
  `/alert PORTFOLIO var > 4` — one-shot, managed via `/alerts`
- Breach alerts include asset names, position sizes, current delta exposure,
  recommended hedge sizes and estimated hedging costs
- Quick-action buttons: ✅ Hedge Now · ½ 50% · 🐢 TWAP · 📈 View Analytics ·
  🎚 Adjust Threshold · 🔕 Mute · ✖️ Dismiss
- Inline-button menus with in-place message editing (live-refreshing dashboard)
- Positions, thresholds, alerts, journal and subscribers persist across
  restarts (JSON store)

**Bonus systems**
- **ML volatility forecasting & hedge timing** (`/forecast BTC`): EWMA,
  GARCH(1,1) fitted by maximum likelihood, and a ridge-regression model on
  realized-vol features — ensembled into a next-24h forecast, a
  hedge-now / neutral / can-wait timing signal, and an options-cheap/rich
  hint vs Deribit implied vol
- **Multi-asset portfolio hedging** (`/hedge_portfolio`): beta-sized perp
  hedges across every exposed asset at once, with portfolio VaR quoted
  before/after the full program (cross-asset correlations flow through the
  net-delta-weighted VaR)
- **Advanced options strategies** (`/strategy BTC straddle|butterfly|iron_condor`):
  multi-leg structures built from the live Deribit chain with per-leg cost
  analysis, breakevens / profit zones / max loss in the rationale
- **Backtesting framework** (`/backtest BTC 30d`): replays dynamic
  (threshold-band), periodic and static delta-hedging policies over real
  history — variance reduction, drawdowns, costs, rebalance counts, plus an
  equity-curve chart
- **Regulatory compliance** (`/report`): timestamped position & risk report
  exported as JSON + CSV (positions, exposures vs limits, VaR, Greeks,
  execution digest) with a standard risk disclosure, delivered as documents
- **Performance attribution** (`/effectiveness`): hedge effectiveness —
  variance reduction, VaR and drawdown before/after hedges, and cost-benefit
  (USD of daily VaR removed per USD of hedging cost)

**Engineering**
- **Authentication**: optional `ALLOWED_USER_IDS` allowlist — every command
  and button press is authorization-checked; secrets stay in `.env`
  (gitignored)
- Robust error handling: venue fallback, per-cycle exception isolation in the
  monitor loop, rotating file logs (`logs/bot.log`)
- Clear separation of concerns (exchanges / execution / risk / hedging /
  portfolio / telegram) with 43 unit tests over the quant, execution and
  analytics core

## Project structure

```
spot-hedging-bot/
├── main.py                  # entry point — runs the Telegram bot
├── demo.py                  # risk engine demo without Telegram (smoke test)
├── src/
│   ├── config.py            # .env-driven settings incl. auth allowlist
│   ├── exchanges/
│   │   ├── manager.py       # unified OKX/Bybit access (ccxt), venue fallback
│   │   └── deribit_client.py# Deribit public REST: options, Greeks, IV, chains
│   ├── execution/
│   │   └── router.py        # smart order routing, slippage estimation, TCA
│   ├── ml/
│   │   └── vol_forecast.py  # EWMA / GARCH(1,1) MLE / ridge regression
│   │                        #   ensemble + hedge timing signal
│   ├── backtest/
│   │   └── engine.py        # hedging-policy backtests on real history
│   ├── compliance/
│   │   └── reporting.py     # position reports (JSON/CSV) + risk disclosure
│   ├── risk/
│   │   ├── greeks.py        # Black-Scholes Greeks + implied vol solver
│   │   ├── metrics.py       # VaR, drawdown, correlations, hedge ratio
│   │   ├── stress.py        # scenario engine with option repricing
│   │   ├── attribution.py   # real-time P&L attribution
│   │   ├── effectiveness.py # hedge effectiveness & cost-benefit
│   │   ├── alerts.py        # user-configurable custom alerts
│   │   └── thresholds.py    # configurable limits + breach evaluation
│   ├── portfolio/
│   │   ├── models.py        # positions (spot / perp hedge / option hedge)
│   │   └── journal.py       # persistent hedge execution journal + costs
│   ├── hedging/
│   │   ├── strategies.py    # perp, puts, covered calls, collars, straddles,
│   │   │                    #   butterflies, iron condors
│   │   └── engine.py        # risk snapshots, monitor loop, dynamic
│   │                        #   rebalancing, analytics, paper execution
│   └── tg/                  # Telegram bot (handlers, keyboards, charts,
│                            #   formatting, auth guard)
└── tests/                   # 60 unit tests: quant, execution, analytics, ML
```

## Setup

1. **Python environment** (3.10+):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows  (source .venv/bin/activate on Linux/Mac)
   pip install -r requirements.txt
   ```

2. **Create the Telegram bot**: message [@BotFather](https://t.me/BotFather),
   send `/newbot`, and copy the token.

3. **Configure**:
   ```bash
   copy .env.example .env        # cp on Linux/Mac
   # edit .env and paste your TELEGRAM_BOT_TOKEN
   ```

4. **Run**:
   ```bash
   python main.py                # start the bot, then /start it in Telegram
   python demo.py                # or: risk engine demo without Telegram
   python -m pytest tests/ -q    # unit tests
   ```

## Bot commands

| Command | Description |
|---|---|
| `/start` | Register for alerts, show the main menu |
| `/monitor_risk BTC 0.5 5000` | Configure & start monitoring: track 0.5 BTC, alert when \|net delta\| > $5,000 |
| `/monitoring on\|off\|status` | Start / stop / inspect the risk monitoring service |
| `/add BTC 0.5` | Track a spot position (negative size = short, optional entry price) |
| `/positions` | List positions with one-tap close buttons |
| `/portfolio`, `/risk` | Live risk dashboard (refreshes in place) |
| `/hedge BTC [perp\|put\|call\|collar\|all]` | Propose hedges with routing & cost analysis |
| `/hedge_now BTC 0.25` | Manually trigger an immediate smart-routed perp hedge |
| `/hedge_status BTC` | Live hedge book: positions, P&L, coverage %, lifetime costs |
| `/hedge_history BTC 7d` | Historical executions & cost analysis (24h/7d/4w windows) |
| `/pnl` | Real-time P&L attribution: spot vs hedges vs costs |
| `/stress` | Stress test across market shock scenarios |
| `/chart price\|var\|corr\|pnl\|stress [ASSET]` | Interactive charts sent as images |
| `/summary now\|off\|HOURS` | Periodic risk summaries to all subscribers |
| `/alert BTC price > 65000` | Custom one-shot risk alerts (`/alerts` to manage) |
| `/options ETH` | Deribit ATM put chain with Greeks and IV |
| `/forecast BTC` | ML vol forecast (EWMA/GARCH/ridge ensemble) + hedge timing signal |
| `/hedge_portfolio` | Multi-asset hedge program with portfolio VaR before/after |
| `/strategy BTC straddle\|butterfly\|iron_condor [N]` | Advanced multi-leg option structures |
| `/backtest BTC 14d [THRESHOLD]` | Validate hedging policies on real history (+ chart) |
| `/effectiveness` | Hedge effectiveness & cost-benefit analysis |
| `/report` | Regulatory position report: JSON + CSV + risk disclosure |
| `/set_threshold delta\|var\|min_notional\|rebalance\|large_trade VALUE` | Adjust risk limits |
| `/auto_hedge on\|off` or `/auto_hedge perp 5000` | Configure automated hedging: strategy + threshold |

## How the risk math works

- **Hedge ratio**: `beta = cov(r_spot, r_perp) / var(r_perp)` over hourly log
  returns — the minimum-variance hedge size per unit of spot. Correlation and
  R² are reported so you can judge hedge quality.
- **Net delta** per asset = spot units + perp hedge units + Σ(option contracts
  × BS delta). Option deltas are recomputed from live spot every cycle.
- **VaR**: portfolio return series is built from net-delta-weighted asset
  prices (so hedges genuinely reduce VaR), then measured both parametrically
  (Gaussian, √t-scaled to 1 day) and by historical simulation.
- **Thresholds**: breaches of per-asset delta limits (or the global
  `max_delta_usd`) and `max_var_pct` (portfolio) trigger the hedging pipeline;
  hedged assets whose residual delta drifts outside the rebalance band are
  re-hedged dynamically.
- **Execution costs**: for perp hedges the router walks every venue's live
  order book, adds taker fees, and greedily fills across the merged book —
  the resulting split, VWAP, slippage (bps) and fee estimate are shown in
  every alert so the user can weigh protection against cost.

## Troubleshooting

- **OKX/Bybit unreachable (timeouts)** — some networks geo-block these venues.
  The manager automatically falls back to the next venue in `EXCHANGE_VENUES`
  (Binance, KuCoin by default); risk math is identical on any venue.
- **`Could not contact DNS servers` (aiodns)** — the code already forces
  aiohttp's threaded OS resolver, which avoids this known aiodns issue on
  Windows.

## Notes & roadmap

- Execution is paper-traded by design (free demo). Live execution would plug
  into the same `HedgeOrder` objects via ccxt private endpoints.
- The ML vol models (GARCH MLE, ridge regression) run on CPU in-process;
  GPU-heavy extensions (Monte-Carlo VaR, vol-surface fitting, deep vol
  models) are planned to run on Kaggle / Google Colab free tier.
- Not financial advice; educational project.
