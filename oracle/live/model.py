"""One record for everything the world reports, whatever sensor or newsroom it came from."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

# layer -> (label, is it physically measured, or reported by people?)
LAYERS: dict[str, tuple[str, str]] = {
    "quake": ("Earthquake", "sensor"),
    "fire": ("Heat / fire", "sensor"),
    "volcano": ("Volcano", "sensor"),
    "storm": ("Storm", "sensor"),
    "flood": ("Flood", "sensor"),
    "disaster": ("Disaster alert", "sensor"),
    "jamming": ("GPS interference", "sensor"),
    "outage": ("Internet outage", "sensor"),
    "air": ("Air activity", "sensor"),
    "naval": ("Naval movement", "report"),
    "conflict": ("Conflict", "report"),
    "maritime": ("Shipping incident", "report"),
    "unrest": ("Unrest", "report"),
    "launch": ("Space launch", "report"),
    "space": ("Space weather", "sensor"),
}


@dataclass
class Signal:
    id: str
    source: str  # feed key: usgs, firms, gdelt, news, ...
    layer: str
    time: datetime
    lat: float
    lon: float
    title: str
    severity: float = 0.3  # 0-1, how big this would be if true
    trust: float = 0.7  # 0-1, how often this kind of report is right
    radius_km: float = 10.0  # location uncertainty / extent
    url: str = ""
    place: str = ""
    country: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["time"] = self.time.isoformat(timespec="seconds")
        for k in ("lat", "lon"):
            d[k] = round(d[k], 4)
        for k in ("severity", "trust", "radius_km"):
            d[k] = round(d[k], 2)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Signal:
        d = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        t = d["time"]
        d["time"] = t if isinstance(t, datetime) else datetime.fromisoformat(t)
        return cls(**d)


def sid(*parts: object) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


def now() -> datetime:
    return datetime.now(timezone.utc)
