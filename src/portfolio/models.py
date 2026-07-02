"""Portfolio and position models with JSON persistence.

A portfolio holds spot positions plus any hedges (perpetual futures or
options) that were opened against them. Hedge executions in this demo are
paper-traded: fills are simulated at the live mark price fetched from the
exchange, so no API keys or funds are required.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# Position kinds
SPOT = "spot"
PERP_HEDGE = "perp_hedge"
OPTION_HEDGE = "option_hedge"


@dataclass
class Position:
    symbol: str                 # unified symbol, e.g. "BTC/USDT"
    side: str                   # "long" or "short"
    size: float                 # base-asset units (contracts for options)
    entry_price: float
    kind: str = SPOT
    exchange: str = "okx"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    opened_at: float = field(default_factory=time.time)
    # Options metadata: instrument name, strike, expiry (ts), option_type
    meta: dict = field(default_factory=dict)

    @property
    def base_asset(self) -> str:
        return self.symbol.split("/")[0].split("-")[0]

    @property
    def signed_size(self) -> float:
        return self.size if self.side == "long" else -self.size

    def notional(self, price: float) -> float:
        return abs(self.size) * price


class Portfolio:
    """In-memory portfolio persisted to a JSON file."""

    def __init__(self, path: Path):
        self._path = path
        self.positions: Dict[str, Position] = {}
        self._load()

    # -- persistence -------------------------------------------------------

    def _load(self) -> None:
        if self._path.exists():
            raw = json.loads(self._path.read_text())
            self.positions = {p["id"]: Position(**p) for p in raw}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(p) for p in self.positions.values()]
        self._path.write_text(json.dumps(payload, indent=2))

    # -- mutation ----------------------------------------------------------

    def add(self, position: Position) -> Position:
        self.positions[position.id] = position
        self._save()
        return position

    def remove(self, position_id: str) -> Optional[Position]:
        pos = self.positions.pop(position_id, None)
        if pos:
            self._save()
        return pos

    # -- queries -----------------------------------------------------------

    def all(self) -> List[Position]:
        return list(self.positions.values())

    def by_kind(self, kind: str) -> List[Position]:
        return [p for p in self.positions.values() if p.kind == kind]

    def assets(self) -> List[str]:
        return sorted({p.base_asset for p in self.positions.values()})

    def spot_delta_units(self, asset: str) -> float:
        """Net spot exposure in base-asset units."""
        return sum(
            p.signed_size
            for p in self.positions.values()
            if p.kind == SPOT and p.base_asset == asset
        )

    def perp_hedge_units(self, asset: str) -> float:
        """Net perpetual hedge exposure in base-asset units (signed)."""
        return sum(
            p.signed_size
            for p in self.positions.values()
            if p.kind == PERP_HEDGE and p.base_asset == asset
        )

    def option_positions(self, asset: str) -> List[Position]:
        return [
            p for p in self.positions.values()
            if p.kind == OPTION_HEDGE and p.base_asset == asset
        ]
