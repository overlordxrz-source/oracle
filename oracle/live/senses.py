"""The slow senses: orbits, radar noise, rocket plumes and the rule-writing loop, run on a timer and sealed.

Each step saves its latest answer in the live database, so the screen never waits for a download."""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timedelta, timezone

from ..http import log

EVERY = {"orbits": 6 * 3600, "radar": 24 * 3600, "loop": 12 * 3600, "plumes": 600}
UTC = timezone.utc
_busy = threading.Lock()


def _iso(t: float) -> str:
    return f"{datetime.fromtimestamp(t, UTC):%Y-%m-%dT%H:%M:%SZ}"


def orbits(hub) -> dict:
    from ..orbit import Elements, survey

    el = Elements()
    try:
        pulled = el.pull()
        d = survey(el) | {"pulled": {k: str(v) for k, v in pulled.items()}}
    finally:
        el.close()
    t = time.time()
    rows = [
        (f"pair:{p['a_norad']}:{p['b_norad']}", "space.pair", "celestrak", t,
         {k: p[k] for k in ("a", "b", "a_owner", "b_owner", "kind", "lon")} | {"min_km": round(p["min_km"], -1)})
        for p in d["pairs"] if p["state"]
    ]  # fmt: skip
    rows += [(f"burn:{b['norad']}:{b['when'][:10]}", "space.burn", "celestrak", b["t"], {k: b[k] for k in ("name", "owner", "da_m", "di_deg", "dv_ms", "when")}) for b in d["burns"]]
    hub._seal(lambda: hub.box.add(rows))
    return d


def radar(hub) -> dict:
    from ..radarweather import survey

    d = {"regions": survey()}
    hub._seal(
        lambda: hub.box.add(
            (f"radar:{r['key']}:{x['z']}", "radar.region", "sentinel-1", datetime.fromisoformat(x["z"]).replace(tzinfo=UTC).timestamp(),
             {k: x[k] for k in ("region", "a", "z", "pictures", "moments", "spoiled", "share")})
            for r in d["regions"] for x in r["readings"] if x["moments"]
        )
    )  # fmt: skip
    return d


def loop(hub) -> dict:
    from . import crucible

    d = crucible.update()
    hub._seal(lambda: hub.box.add(crucible.to_seal(d)))
    return crucible.board(d)


def plumes(hub) -> dict:
    """Look back at every launch that was due: did a weather satellite see it go?

    Pads named in ORACLE_PADS are watched all the time as well (about 0.3 to 1 GB a day each)."""
    from .. import launch as L
    from ..gazetteer import distance_km

    old = hub.db.get("sense:plumes") or {}
    seen: list[dict] = old.get("seen", [])
    done = {x["key"] for x in seen}
    now = datetime.now(UTC)
    with hub.lock:
        due = [s for s in hub.signals.values() if s.layer == "launch" and timedelta(minutes=14) < now - s.time < timedelta(hours=20)]
    r = None
    for s in due:
        pad = next((k for k, p in L.PADS.items() if distance_km(s.lat, s.lon, p[1], p[2]) < 120), None)
        key = f"{s.id}:{s.time:%Y%m%d%H%M}"
        if not pad or key in done:
            continue
        r = r or L.Reader()
        hits = [p for p in L.look(pad, s.time - timedelta(minutes=1), s.time + timedelta(minutes=8), r) if L.believable(p)]
        seen.append({"key": key, "pad": pad, "title": s.title, "due": _iso(s.time.timestamp()), "lat": s.lat, "lon": s.lon, "plumes": [p.dict() for p in hits[:8]], "asked": True})
    for pad in filter(None, os.environ.get("ORACLE_PADS", "").replace(" ", "").split(",")):
        if pad in L.PADS:
            r = r or L.Reader()
            for p in L.look(pad, now - timedelta(minutes=26), now - timedelta(minutes=6), r):
                key = f"{pad}:{p.t[:15]}"
                if L.believable(p) and key not in done | {x["key"] for x in seen}:
                    seen.append({"key": key, "pad": pad, "title": f"Unannounced plume near {p.pad}", "due": p.t, "lat": p.lat, "lon": p.lon, "plumes": [p.dict()], "asked": False})
    fresh = [x for x in seen if x["key"] not in done and x["plumes"]]
    hub._seal(
        lambda: hub.box.add(
            (f"plume:{x['key']}", "space.launch", "weather satellites", datetime.fromisoformat(x["plumes"][0]["t"]).timestamp(), {k: x[k] for k in ("title", "pad", "due", "plumes", "asked")})
            for x in fresh
        )
    )
    return {"seen": seen[-120:]}


STEPS = {"plumes": plumes, "orbits": orbits, "loop": loop, "radar": radar}


def run(hub, name: str) -> dict:
    """Run one sense now and keep the answer. A failure keeps the last good one and says so."""
    with _busy:  # one download-heavy job at a time
        k = f"sense:{name}"
        try:
            d = STEPS[name](hub) | {"at": time.time(), "error": ""}
        except Exception as exc:  # noqa: BLE001 - a dead source must not stop the others
            log(f"  {name}: {type(exc).__name__}: {exc}")
            d = (hub.db.get(k) or {}) | {"error": f"{type(exc).__name__}: {str(exc)[:160]}", "tried": time.time()}
        hub.db.put(k, d)
        return d


def latest(hub, name: str) -> dict:
    return hub.db.get(f"sense:{name}") or {"at": None, "error": ""}


def due(hub) -> list[str]:
    t = time.time()
    out = []
    for k, every in EVERY.items():
        d = latest(hub, k)
        if t - max(d.get("at") or 0, d.get("tried") or 0) >= every:
            out.append(k)
    return out
