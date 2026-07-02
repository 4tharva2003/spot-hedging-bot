"""Unified market-data access across OKX, Bybit (via ccxt) and Deribit.

Only public, unauthenticated endpoints are used — free for demo purposes.
OKX is the primary venue for spot and perpetual prices and Bybit the first
fallback; extra fallback venues (Binance, KuCoin by default) cover networks
where the primary venues are geo-blocked. Deribit provides the options chain.

The venue list is configurable via the EXCHANGE_VENUES env var, e.g.
EXCHANGE_VENUES=okx,bybit,binance,kucoin
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import aiohttp
import ccxt.async_support as ccxt
import numpy as np

from .deribit_client import DeribitClient

logger = logging.getLogger(__name__)

DEFAULT_VENUES = "okx,bybit,binance,kucoin"


def threaded_dns_session() -> aiohttp.ClientSession:
    """aiohttp session using the OS resolver instead of aiodns/c-ares.

    aiodns fails with 'Could not contact DNS servers' on many Windows
    machines; the threaded resolver delegates to the system and always works.
    Must be called from inside a running event loop.
    """
    return aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(resolver=aiohttp.ThreadedResolver())
    )


def perp_symbol(spot_symbol: str) -> str:
    """Map a unified spot symbol to its USDT-margined perpetual ("BTC/USDT" -> "BTC/USDT:USDT")."""
    return f"{spot_symbol}:USDT"


class ExchangeManager:
    def __init__(self, venues: Optional[List[str]] = None):
        names = venues or [
            v.strip().lower()
            for v in os.getenv("EXCHANGE_VENUES", DEFAULT_VENUES).split(",")
            if v.strip()
        ]
        self._venues: Dict[str, ccxt.Exchange] = {}
        for name in names:
            try:
                self._venues[name] = getattr(ccxt, name)(
                    {"enableRateLimit": True, "timeout": 15000}
                )
            except AttributeError:
                logger.warning("Unknown ccxt exchange %r skipped", name)
        self.deribit = DeribitClient()

    @property
    def venue_names(self) -> List[str]:
        return list(self._venues)

    async def _venue(self, name: str) -> ccxt.Exchange:
        """Return the client with a working DNS-safe session attached."""
        ex = self._venues[name]
        if ex.session is None:
            ex.session = threaded_dns_session()
        return ex

    async def fetch_orderbook(self, venue: str, symbol: str, limit: int = 50) -> dict:
        """Raw order book from one specific venue (no fallback) — used by the
        smart order router, which needs per-venue depth to compare costs."""
        ex = await self._venue(venue)
        return await ex.fetch_order_book(symbol, limit=limit)

    async def close(self) -> None:
        for ex in self._venues.values():
            try:
                await ex.close()
            except Exception:  # noqa: BLE001 - best-effort shutdown
                pass
        await self.deribit.close()

    # -- prices --------------------------------------------------------------

    async def get_price(self, symbol: str, venue: Optional[str] = None) -> float:
        """Last traded price with automatic fallback across venues."""
        order = ([venue] if venue in self._venues else []) + [
            v for v in self._venues if v != venue
        ]
        last_err: Optional[Exception] = None
        for name in order:
            try:
                ex = await self._venue(name)
                ticker = await ex.fetch_ticker(symbol)
                return float(ticker["last"])
            except Exception as err:  # noqa: BLE001
                last_err = err
                logger.warning("fetch_ticker %s failed on %s: %s", symbol, name, err)
        raise RuntimeError(f"Could not fetch price for {symbol}: {last_err}")

    async def get_spot_price(self, asset: str) -> float:
        return await self.get_price(f"{asset}/USDT")

    async def get_perp_price(self, asset: str) -> float:
        return await self.get_price(perp_symbol(f"{asset}/USDT"))

    async def get_orderbook_top(self, symbol: str, venue: Optional[str] = None) -> Dict[str, float]:
        order = ([venue] if venue in self._venues else []) + [
            v for v in self._venues if v != venue
        ]
        last_err: Optional[Exception] = None
        for name in order:
            try:
                ex = await self._venue(name)
                ob = await ex.fetch_order_book(symbol, limit=5)
                return {
                    "bid": float(ob["bids"][0][0]) if ob["bids"] else 0.0,
                    "ask": float(ob["asks"][0][0]) if ob["asks"] else 0.0,
                    "bid_size": float(ob["bids"][0][1]) if ob["bids"] else 0.0,
                    "ask_size": float(ob["asks"][0][1]) if ob["asks"] else 0.0,
                }
            except Exception as err:  # noqa: BLE001
                last_err = err
                logger.warning("fetch_order_book %s failed on %s: %s", symbol, name, err)
        raise RuntimeError(f"Could not fetch order book for {symbol}: {last_err}")

    # -- history -------------------------------------------------------------

    async def get_close_series(
        self, symbol: str, timeframe: str = "1h", limit: int = 200,
        venue: Optional[str] = None,
    ) -> np.ndarray:
        """Historical close prices (oldest first), with venue fallback."""
        order = ([venue] if venue in self._venues else []) + [
            v for v in self._venues if v != venue
        ]
        last_err: Optional[Exception] = None
        for name in order:
            try:
                ex = await self._venue(name)
                candles = await ex.fetch_ohlcv(symbol, timeframe, limit=limit)
                if candles:
                    return np.array([c[4] for c in candles], dtype=float)
            except Exception as err:  # noqa: BLE001
                last_err = err
                logger.warning("fetch_ohlcv %s failed on %s: %s", symbol, name, err)
        raise RuntimeError(f"Could not fetch OHLCV for {symbol}: {last_err}")

    async def get_spot_and_perp_history(
        self, asset: str, timeframe: str = "1h", limit: int = 200
    ) -> Dict[str, np.ndarray]:
        spot = await self.get_close_series(f"{asset}/USDT", timeframe, limit)
        perp = await self.get_close_series(perp_symbol(f"{asset}/USDT"), timeframe, limit)
        return {"spot": spot, "perp": perp}

    # -- options (Deribit) -----------------------------------------------------

    async def get_option_candidates(
        self, asset: str, option_type: str = "put", count: int = 4
    ) -> List:
        if asset.upper() not in ("BTC", "ETH"):
            return []  # Deribit lists options for BTC/ETH (plus a few alts)
        return await self.deribit.get_atm_options(asset.upper(), option_type, count)

    async def get_hedge_put_candidates(self, asset: str, count: int = 4) -> List:
        return await self.get_option_candidates(asset, "put", count)

    async def get_option_chain(self, asset: str, n_strikes: int = 8) -> dict:
        """Near-ATM chain (puts + calls, nearest expiry) for multi-leg strategies."""
        if asset.upper() not in ("BTC", "ETH"):
            return {"puts": [], "calls": [], "expiry_ts": 0.0}
        return await self.deribit.get_chain(asset.upper(), n_strikes)
