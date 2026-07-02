"""User-configurable custom risk alerts (set via /alert in Telegram).

One-shot rules checked every monitor cycle, e.g.:
    price of BTC > 65000, |net delta| of ETH > 12000, portfolio VaR > 4%.
Fired alerts are removed automatically so they only notify once.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Tuple

METRICS = ("price", "delta", "var")
OPS = (">", "<")


@dataclass(frozen=True)
class CustomAlert:
    chat_id: int
    asset: str            # asset symbol, or "PORTFOLIO" for var
    metric: str           # "price" | "delta" (|net delta| USD) | "var" (% of notional)
    op: str               # ">" | "<"
    value: float
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    created: float = field(default_factory=time.time)

    def describe(self) -> str:
        unit = "%" if self.metric == "var" else " USD"
        subject = {"price": f"{self.asset} price",
                   "delta": f"{self.asset} |net delta|",
                   "var": "portfolio VaR"}[self.metric]
        return f"{subject} {self.op} {self.value:,.2f}{unit}"


class AlertStore:
    """JSON-persisted set of custom alerts."""

    def __init__(self, path: Path):
        self._path = path
        self.alerts: List[CustomAlert] = []
        if path.exists():
            self.alerts = [CustomAlert(**a) for a in json.loads(path.read_text())]

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps([asdict(a) for a in self.alerts], indent=2))

    def add(self, alert: CustomAlert) -> CustomAlert:
        self.alerts.append(alert)
        self._save()
        return alert

    def remove(self, alert_id: str) -> bool:
        before = len(self.alerts)
        self.alerts = [a for a in self.alerts if a.id != alert_id]
        if len(self.alerts) != before:
            self._save()
            return True
        return False

    def for_chat(self, chat_id: int) -> List[CustomAlert]:
        return [a for a in self.alerts if a.chat_id == chat_id]

    def check(self, report) -> List[Tuple[CustomAlert, float]]:
        """Return (alert, observed_value) for every fired rule and remove
        fired rules (one-shot semantics)."""
        fired: List[Tuple[CustomAlert, float]] = []
        for alert in list(self.alerts):
            observed = None
            if alert.metric == "var":
                observed = report.var_pct
            elif alert.asset in report.assets:
                risk = report.assets[alert.asset]
                observed = (risk.spot_price if alert.metric == "price"
                            else abs(risk.net_delta_usd))
            if observed is None:
                continue
            hit = observed > alert.value if alert.op == ">" else observed < alert.value
            if hit:
                fired.append((alert, observed))
                self.remove(alert.id)
        return fired


def parse_alert(chat_id: int, args: List[str]) -> CustomAlert:
    """Parse '/alert BTC price > 65000' style arguments (op may be attached)."""
    if len(args) == 3:  # e.g. ["BTC", "price", ">65000"]
        asset, metric, expr = args
        op, value = expr[0], expr[1:]
    elif len(args) == 4:
        asset, metric, op, value = args
    else:
        raise ValueError("expected: ASSET METRIC >|< VALUE")
    asset = asset.upper()
    metric = metric.lower()
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {', '.join(METRICS)}")
    if op not in OPS:
        raise ValueError("operator must be > or <")
    if metric == "var":
        asset = "PORTFOLIO"
    return CustomAlert(chat_id=chat_id, asset=asset, metric=metric,
                       op=op, value=float(value))
