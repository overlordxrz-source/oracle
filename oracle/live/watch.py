"""Watch zones: draw a circle anywhere and Oracle tells you when something new happens in it.

A zone fires once per new thing: a situation, a military aircraft entering, an aircraft
starting to circle, a new free satellite image, or fresh heat from orbit on ground that
wasn't hot before. Alerts are kept in the database, so they survive a restart.
"""

from __future__ import annotations

import time
import uuid
from typing import TYPE_CHECKING

import numpy as np

from ..gazetteer import distance_km, near

if TYPE_CHECKING:
    from .hub import Hub

KEEP_ALERTS = 300
MAX_ZONES = 50


def zones(h: Hub) -> list[dict]:
    return h.db.get("zones", [])


def alerts(h: Hub) -> list[dict]:
    return h.db.get("alerts", [])


def add(h: Hub, lat: float, lon: float, radius_km: float, name: str = "") -> dict:
    zs = zones(h)
    if len(zs) >= MAX_ZONES:
        raise ValueError(f"at most {MAX_ZONES} zones")
    z = {
        "id": uuid.uuid4().hex[:10],
        "name": (name or near(lat, lon)[0])[:80],
        "lat": round(lat, 4),
        "lon": round(lon, 4),
        "radius_km": round(radius_km, 1),
        "since": time.time(),
        "seen": [],
    }
    # What is there already is the starting picture, not news.
    z["seen"] = [k for k, *_ in _inside(h, z)]
    h.db.put("zones", [*zs, z])
    return z


def remove(h: Hub, zid: str) -> bool:
    zs = zones(h)
    keep = [z for z in zs if z["id"] != zid]
    h.db.put("zones", keep)
    h.db.put("alerts", [a for a in alerts(h) if a["zone"] != zid])
    return len(keep) < len(zs)


def _inside(h: Hub, z: dict) -> list[tuple[str, str, str, float, float]]:
    """-> (key, kind, text, lat, lon) for everything in the zone right now."""
    from . import feeds

    la, lo, r = z["lat"], z["lon"], z["radius_km"]
    out = []
    for s in h.situations:
        if s.score >= 0.12 and distance_km(la, lo, s.lat, s.lon) <= r + min(s.radius_km, 25):
            out.append((f"s:{s.id}", "situation", s.title, s.lat, s.lon))
    day = time.strftime("%Y%m%d", time.gmtime())
    for a in h.air.snapshot():
        if not a.get("ground") and distance_km(la, lo, a["lat"], a["lon"]) <= r:
            what = " ".join(x for x in (a.get("call"), a.get("type"), f"({a['role']})") if x)
            out.append((f"a:{a['id']}:{day}", "aircraft", f"Military aircraft {what} entered", a["lat"], a["lon"]))
    for o in h.orbits:
        if distance_km(la, lo, o["lat"], o["lon"]) <= r + o["radius_km"]:
            out.append((f"o:{o['id']}:{day}", "orbit", f"{o['call'] or o['type']} ({o['role']}) is circling", o["lat"], o["lon"]))
    pts = feeds.HEAT.pts
    if len(pts):
        box = np.abs(pts[:, 0] - la) < r / 111
        for p in pts[box & (pts[:, 2] > 5)][:400]:
            if (
                distance_km(la, lo, p[0], p[1]) <= r
                and feeds.HEAT.days_hot(p[0], p[1], time.strftime("%Y-%m-%d", time.gmtime(p[3]))) == 0
            ):
                out.append(
                    (f"h:{p[0]:.1f}:{p[1]:.1f}:{day}", "heat", f"New heat from orbit, {p[2]:.0f} MW", float(p[0]), float(p[1]))
                )
    return out


def check(h: Hub) -> list[dict]:
    """Compare every zone with what was already known there; returns the new alerts."""
    zs = zones(h)
    fresh = []
    for z in zs:
        seen = set(z["seen"])
        for key, kind, text, lat, lon in _inside(h, z):
            if key in seen:
                continue
            seen.add(key)
            z["seen"].append(key)
            fresh.append({"id": uuid.uuid4().hex[:10], "zone": z["id"], "zone_name": z["name"], "t": time.time(), "kind": kind,
                          "text": text, "lat": round(lat, 4), "lon": round(lon, 4), "ref": key.split(":")[1]})  # fmt: skip
        z["seen"] = z["seen"][-2000:]
    if fresh:
        # Merge with the stored list: a zone may have been added or removed meanwhile.
        done = {z["id"]: z["seen"] for z in zs}
        now_zones = [{**z, "seen": done.get(z["id"], z["seen"])} for z in zones(h)]
        alive = {z["id"] for z in now_zones}
        h.db.put("zones", now_zones)
        h.db.put("alerts", ([a for a in fresh if a["zone"] in alive] + alerts(h))[:KEEP_ALERTS])
    return fresh
