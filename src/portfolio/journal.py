"""Trade journal: persistent record of every hedge execution.

Powers /hedge_history (historical performance and costs) and the cost side
of P&L attribution. Each executed hedge leg becomes one immutable record.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass(frozen=True)
class HedgeRecord:
    asset: str
    instrument: str
    kind: str              # "perp" | "option"
    side: str              # "long" | "short"
    size: float
    fill_price: float
    strategy: str          # "perp", "protective_put", ..., "manual", "rebalance"
    venue: str
    slippage_usd: float
    fee_usd: float
    position_id: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    ts: float = field(default_factory=time.time)

    @property
    def notional(self) -> float:
        return abs(self.size) * self.fill_price

    @property
    def cost_usd(self) -> float:
        return self.slippage_usd + self.fee_usd


@dataclass(frozen=True)
class HistorySummary:
    records: List[HedgeRecord]
    count: int
    total_notional: float
    total_slippage: float
    total_fees: float

    @property
    def total_cost(self) -> float:
        return self.total_slippage + self.total_fees

    @property
    def avg_cost_bps(self) -> float:
        return (self.total_cost / self.total_notional * 1e4) if self.total_notional else 0.0


class TradeJournal:
    """Append-only JSON journal of hedge executions."""

    def __init__(self, path: Path):
        self._path = path
        self._records: List[HedgeRecord] = []
        if path.exists():
            self._records = [HedgeRecord(**r) for r in json.loads(path.read_text())]

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps([asdict(r) for r in self._records], indent=2))

    def record(self, rec: HedgeRecord) -> HedgeRecord:
        self._records.append(rec)
        self._save()
        return rec

    def query(
        self,
        asset: Optional[str] = None,
        since_ts: Optional[float] = None,
        strategy: Optional[str] = None,
    ) -> List[HedgeRecord]:
        out = self._records
        if asset:
            out = [r for r in out if r.asset == asset.upper()]
        if since_ts is not None:
            out = [r for r in out if r.ts >= since_ts]
        if strategy:
            out = [r for r in out if r.strategy == strategy]
        return sorted(out, key=lambda r: r.ts)

    def summary(
        self, asset: Optional[str] = None, since_ts: Optional[float] = None
    ) -> HistorySummary:
        records = self.query(asset, since_ts)
        return HistorySummary(
            records=records,
            count=len(records),
            total_notional=sum(r.notional for r in records),
            total_slippage=sum(r.slippage_usd for r in records),
            total_fees=sum(r.fee_usd for r in records),
        )

    def costs_by_asset(self, since_ts: Optional[float] = None) -> dict:
        out: dict = {}
        for r in self.query(since_ts=since_ts):
            out[r.asset] = out.get(r.asset, 0.0) + r.cost_usd
        return out
