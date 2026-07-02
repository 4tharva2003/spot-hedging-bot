"""Deribit public API client for options market data (no API key required).

Deribit's `/api/v2/public/*` endpoints are free and unauthenticated. Option
tickers include exchange-computed Greeks and mark IV, which we use both
directly and as inputs to our own Black-Scholes calculations for
cross-validation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import aiohttp

BASE_URL = "https://www.deribit.com/api/v2"


@dataclass(frozen=True)
class OptionQuote:
    instrument: str          # e.g. "BTC-27MAR26-100000-P"
    option_type: str         # "call" | "put"
    strike: float
    expiry_ts: float         # unix seconds
    underlying_price: float
    mark_price_usd: float    # mark price converted to USD
    bid_usd: float           # best bid in USD (0 if none)
    ask_usd: float           # best ask in USD (0 if none)
    mark_iv: float           # implied vol as decimal (0.65 = 65%)
    delta: float
    gamma: float
    theta: float
    vega: float

    @property
    def t_years(self) -> float:
        return max((self.expiry_ts - time.time()) / (365.0 * 86400.0), 0.0)


class DeribitClient:
    def __init__(self):
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get(self, path: str, params: dict) -> dict:
        if self._session is None or self._session.closed:
            # OS resolver instead of aiodns — see exchanges.manager.threaded_dns_session
            self._session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(resolver=aiohttp.ThreadedResolver())
            )
        async with self._session.get(f"{BASE_URL}{path}", params=params) as resp:
            resp.raise_for_status()
            payload = await resp.json()
            if "error" in payload:
                raise RuntimeError(f"Deribit error: {payload['error']}")
            return payload["result"]

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    async def get_index_price(self, currency: str) -> float:
        result = await self._get(
            "/public/get_index_price", {"index_name": f"{currency.lower()}_usd"}
        )
        return float(result["index_price"])

    async def get_option_instruments(self, currency: str) -> List[dict]:
        return await self._get(
            "/public/get_instruments",
            {"currency": currency.upper(), "kind": "option", "expired": "false"},
        )

    async def get_option_quote(self, instrument_name: str) -> OptionQuote:
        t = await self._get("/public/ticker", {"instrument_name": instrument_name})
        parts = instrument_name.split("-")
        greeks = t.get("greeks", {})
        underlying = float(t.get("underlying_price") or t.get("index_price"))
        return OptionQuote(
            instrument=instrument_name,
            option_type="put" if parts[3] == "P" else "call",
            strike=float(parts[2]),
            expiry_ts=0.0,  # filled by callers that have instrument metadata
            underlying_price=underlying,
            mark_price_usd=float(t["mark_price"]) * underlying,  # quoted in base coin
            bid_usd=float(t.get("best_bid_price") or 0.0) * underlying,
            ask_usd=float(t.get("best_ask_price") or 0.0) * underlying,
            mark_iv=float(t.get("mark_iv", 0.0)) / 100.0,
            delta=float(greeks.get("delta", 0.0)),
            gamma=float(greeks.get("gamma", 0.0)),
            theta=float(greeks.get("theta", 0.0)),
            vega=float(greeks.get("vega", 0.0)),
        )

    async def get_chain(self, currency: str, n_strikes: int = 8) -> dict:
        """Puts and calls for the nearest tradable expiry, the ``n_strikes``
        strikes closest to spot — enough to build multi-leg structures
        (straddles, butterflies, iron condors)."""
        index = await self.get_index_price(currency)
        instruments = await self.get_option_instruments(currency)
        future = [i for i in instruments
                  if i["expiration_timestamp"] / 1000 > time.time() + 3 * 86400]
        if not future:
            return {"puts": [], "calls": [], "expiry_ts": 0.0}
        expiry = min(i["expiration_timestamp"] for i in future)
        same = [i for i in future if i["expiration_timestamp"] == expiry]

        chain: dict = {"puts": [], "calls": [], "expiry_ts": expiry / 1000.0}
        for key, suffix in (("puts", "-P"), ("calls", "-C")):
            # Strikes within ±12% of spot, sampled evenly across that range so
            # multi-leg structures get both ATM bodies and OTM wings.
            in_range = sorted(
                (i for i in same
                 if i["instrument_name"].endswith(suffix)
                 and abs(float(i["strike"]) - index) / index <= 0.12),
                key=lambda i: float(i["strike"]),
            )
            if len(in_range) > n_strikes:
                step = (len(in_range) - 1) / (n_strikes - 1)
                idx = sorted({round(k * step) for k in range(n_strikes)})
                in_range = [in_range[k] for k in idx]
            for inst in in_range:
                q = await self.get_option_quote(inst["instrument_name"])
                chain[key].append(
                    OptionQuote(**{**q.__dict__, "expiry_ts": expiry / 1000.0})
                )
        return chain

    async def get_atm_options(
        self, currency: str, option_type: str = "put", count: int = 5
    ) -> List[OptionQuote]:
        """Nearest-the-money options of the requested type, sorted by expiry
        then strike distance. Useful for protective-put hedge selection."""
        index = await self.get_index_price(currency)
        instruments = await self.get_option_instruments(currency)
        suffix = "-P" if option_type == "put" else "-C"
        candidates = [
            i for i in instruments
            if i["instrument_name"].endswith(suffix)
            and i["expiration_timestamp"] / 1000 > time.time() + 3 * 86400
        ]
        # Prefer the nearest expiry bucket, then strikes closest to spot.
        candidates.sort(
            key=lambda i: (
                i["expiration_timestamp"],
                abs(float(i["strike"]) - index),
            )
        )
        quotes: List[OptionQuote] = []
        seen_expiries = set()
        for inst in candidates:
            if len(quotes) >= count:
                break
            expiry = inst["expiration_timestamp"]
            # take at most `count` strikes across the first expiry
            if seen_expiries and expiry not in seen_expiries:
                break
            seen_expiries.add(expiry)
            if abs(float(inst["strike"]) - index) / index > 0.15:
                continue
            quote = await self.get_option_quote(inst["instrument_name"])
            quotes.append(
                OptionQuote(**{**quote.__dict__, "expiry_ts": expiry / 1000.0})
            )
        return quotes
