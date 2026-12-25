"""The waters Oracle watches for dark ships, and the live side of the hunt (``oracle.darkfleet``).

While the server runs, ships' own broadcasts in these waters are kept every few minutes. When
Sentinel-1 passes overhead, its image (public a few hours later) is laid over the broadcasts
from that very minute. The Gulf of Finland and the Aland Sea work without any key
(Fintraffic); the rest need a free aisstream.io key to have broadcasts to compare with.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from ..darkfleet import Hunt, follow, hunt
from ..geo import AOI
from ..imagery import NoData

RECORD_EVERY = 240  # s
NEAR_S = 900  # broadcasts this close to the image count


@dataclass(frozen=True)
class Water:
    key: str
    name: str
    lat: float
    lon: float
    radius_km: float
    why: str
    keyless: bool = False

    @property
    def aoi(self) -> AOI:
        return AOI.from_point(self.lat, self.lon, self.radius_km, self.name)

    @property
    def box(self) -> tuple[float, float, float, float]:
        w, s, e, n = self.aoi.bbox
        return w - 0.3, s - 0.15, e + 0.3, n + 0.15


WATERS = {
    w.key: w
    for w in [
        Water("finland", "Gulf of Finland", 59.95, 26.2, 28, "tanker route out of Primorsk and Ust-Luga", True),
        Water("finland-east", "Gulf of Finland, east", 60.05, 27.6, 25, "anchorages off Ust-Luga", True),
        Water("aland", "Mouth of the Gulf of Finland", 59.55, 22.9, 28, "every ship to or from St Petersburg", True),
        Water("hormuz", "Strait of Hormuz", 26.35, 56.55, 28, "a fifth of the world's oil; heavy AIS spoofing"),
        Water("fujairah", "Fujairah anchorage", 25.25, 56.6, 25, "ship-to-ship transfers"),
        Water("bab", "Bab el-Mandeb", 12.7, 43.3, 25, "Red Sea gate; ships go dark near Yemen"),
        Water("kerch", "Kerch Strait, south", 44.95, 36.55, 25, "Black Sea to Azov"),
        Water("novorossiysk", "Novorossiysk approaches", 44.55, 37.8, 22, "Russian Black Sea oil port"),
        Water("laconia", "Laconian Gulf", 36.5, 22.9, 22, "ship-to-ship transfers of Russian oil"),
        Water("malta", "Hurd Bank, Malta", 35.9, 14.9, 25, "ship-to-ship transfers"),
        Water("johor", "East of Johor", 1.75, 104.6, 28, "ship-to-ship transfers of Iranian oil"),
        Water("taiwan", "Taiwan Strait, middle", 24.6, 119.9, 28, "naval and coast guard activity"),
    ]
}


def record(db, ships: list[dict], t: float | None = None) -> int:
    """Keep broadcasts inside the watched waters."""
    rows = []
    for s in ships:
        la, lo = s["lat"], s["lon"]
        if any(b[0] <= lo <= b[2] and b[1] <= la <= b[3] for b in _BOXES):
            rows.append([s["id"], round(s["t"]), round(la, 5), round(lo, 5), s.get("kt"), s.get("track"), s.get("length_m"), s.get("name", ""), s.get("kind", "")])
    if rows:
        db.frame("ais", rows, t)
    return len(rows)


_BOXES = [w.box for w in WATERS.values()]


def broadcasts(db, water: Water, when: datetime) -> list[dict]:
    """What ships in this water said about themselves around that moment."""
    w, s, e, n = water.box
    t0 = when.timestamp()
    out, seen = [], set()
    for t in db.frame_times("ais", t0 - NEAR_S - RECORD_EVERY):
        if t > t0 + NEAR_S + RECORD_EVERY:
            break
        got = db.frame_at("ais", t, 1)
        for r in got[1] if got else []:
            if (r[0], r[1]) in seen or abs(r[1] - t0) > NEAR_S or not (w <= r[3] <= e and s <= r[2] <= n):
                continue
            seen.add((r[0], r[1]))
            out.append({"mmsi": r[0], "t": datetime.fromtimestamp(r[1], timezone.utc), "lat": r[2], "lon": r[3], "sog": r[4], "cog": r[5],
                        "length_m": r[6], "name": r[7], "kind": r[8]})  # fmt: skip
    return out


def passes_over(water: Water, days: float) -> list:
    from ..search import search

    end = datetime.now(timezone.utc)
    return search(water.aoi, end - timedelta(days=days), end, sources=["sentinel-1"], limit=30, sort="date", min_coverage=0.5).scenes


def hunt_water(db, key: str, n: int = 1, days: float = 14) -> dict:
    """Hunt the newest pass (or the last ``n``) over a watched water, and follow dark hulls between them."""
    water = WATERS[key]
    scenes = passes_over(water, days)
    if not scenes:
        raise NoData(f"no radar pass over {water.name} in the last {days:.0f} days")
    # Prefer passes we were listening during.
    heard = {s.id: broadcasts(db, water, s.datetime) for s in scenes}
    scenes.sort(key=lambda s: (not heard[s.id], -s.datetime.timestamp()))
    hunts: list[Hunt] = []
    for s in scenes[:n]:
        h = hunt(water.aoi, s, heard[s.id], "recorded live" if heard[s.id] else "none recorded")
        hunts.append(h)
    hunts.sort(key=lambda h: h.time, reverse=True)
    out = {
        "water": key, "name": water.name, "why": water.why, "lat": water.lat, "lon": water.lon, "at": round(time.time()),
        "hunts": [h.to_dict() for h in hunts], "followed": follow(hunts) if len(hunts) > 1 else [],
        "listening": bool(db.frame_times("ais", time.time() - 3600)),
    }  # fmt: skip
    old = db.get("dark") or {}
    db.put("dark", {**old, key: out})
    return out


def due(db) -> str | None:
    """A water with a new image that we have broadcasts for and haven't hunted yet."""
    done = db.get("dark") or {}
    tried = db.get("dark_tried") or {}
    t = time.time()
    for key, w in WATERS.items():
        if t - tried.get(key, 0) < 3 * 3600:
            continue
        tried[key] = t
        db.put("dark_tried", tried)
        if not any(broadcasts(db, w, datetime.fromtimestamp(x, timezone.utc)) for x in db.frame_times("ais", t - 4 * 86400)[::60]):
            continue
        last = max((h["time"] for h in done.get(key, {}).get("hunts", [])), default="")
        for s in passes_over(w, 4):
            if s.datetime.isoformat(timespec="minutes") > last and broadcasts(db, w, s.datetime):
                return key
        return None  # one search per call is enough
    return None
