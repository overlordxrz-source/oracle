"""JSON API of the live world."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from .. import jobs, passes
from ..gazetteer import distance_km, near
from . import cue, feeds, movers, watch
from .db import days_ago
from .hub import hub

router = APIRouter(prefix="/api/live", tags=["live"])


@router.get("/world")
def world(limit: int = Query(60, le=300)) -> dict:
    return hub().world(limit)


@router.get("/movers")
def live_movers(ships: bool = True, sky: bool = False) -> dict:
    h = hub()
    return {
        "time": time.time(),
        "aircraft": h.air.snapshot(trails=True),
        "ships": h.sea.snapshot() if ships else [],
        "sky": h.sky if sky else [],
        "squawks": h.squawks,
    }


@router.get("/air")
def air(lat: float = Query(ge=-90, le=90), lon: float = Query(ge=-180, le=180), nm: float = Query(150, gt=0, le=250)) -> dict:
    """All aircraft around a point, for when you zoom in."""
    return {"time": time.time(), "aircraft": movers.air_around(lat, lon, nm)}


@router.get("/track/{tid}")
def track(tid: str) -> dict:
    h = hub()
    t = h.air.get(tid) or h.sea.get(tid)
    if not t:
        raise HTTPException(404, "not in view any more")
    trail = [(p[2], p[1], p[0]) for p in t["trail"]]
    t["orbit"] = movers.orbiting(trail)
    t["near"] = near(round(t["lat"], 2), round(t["lon"], 2))[0]
    return t


@router.get("/situation/{sid}")
def situation(sid: str) -> dict:
    h = hub()
    s = h.situation(sid)
    if s is None:
        raise HTTPException(404, "this situation has faded from the live picture")
    d = s.to_dict()
    d.pop("members")
    d["looks"] = h.db.looks(sid)
    d["watchable"] = cue.watchable(s)
    d["nearby"] = [
        {
            "id": o.id,
            "title": o.title,
            "layer": o.layer,
            "km": round(distance_km(s.lat, s.lon, o.lat, o.lon)),
            "score": round(o.score, 2),
        }
        for o in h.situations[:200]
        if o.id != sid and distance_km(s.lat, s.lon, o.lat, o.lon) < 400
    ][:6]
    d["aircraft"] = [a for a in h.air.snapshot() if distance_km(s.lat, s.lon, a["lat"], a["lon"]) < 350][:20]
    return d


@router.get("/situation/{sid}/passes")
def situation_passes(sid: str) -> dict:
    s = hub().situation(sid)
    if s is None:
        raise HTTPException(404, "unknown situation")
    lat, lon, _, _ = cue.focus(s)
    return cue._passes(lat, lon)


@router.post("/situation/{sid}/look")
def look_now(sid: str) -> dict:
    """Send the satellites now instead of waiting for the automatic queue."""
    h = hub()
    s = h.situation(sid)
    if s is None:
        raise HTTPException(404, "unknown situation")
    if not cue.watchable(s):
        raise HTTPException(400, f"too vague to point a satellite at: the position is only known to {s.radius_km:.0f} km")

    def run() -> dict:
        try:
            r = cue.look(s)
        except Exception as exc:  # noqa: BLE001
            r = cue.failed(s, exc)
        h.attach(sid, r)
        return r

    return {"job": jobs.submit("look", run)}


class SharpBody(BaseModel):
    lat: float
    lon: float
    detect: bool = True


@router.post("/sharp")
def sharp_look(body: SharpBody) -> dict:
    """The sharpest free imagery of a point, with YOLO's count of what's on it."""
    from .sharp import dossier

    return {"job": jobs.submit("sharp", dossier, body.lat, body.lon, body.detect)}


@router.get("/look/{cid}/{which}")
def look_image(cid: str, which: str) -> FileResponse:
    p = cue.image_path(cid, which) if which in ("before", "after", "overlay") else None
    if p is None:
        raise HTTPException(404, "no such image")
    return FileResponse(p, headers={"Cache-Control": "max-age=86400"})


@router.get("/signals")
def signals(hours: float = Query(24, gt=0, le=720), layer: str | None = None, limit: int = Query(1000, le=5000)) -> list[dict]:
    return [s.to_dict() for s in hub().db.signals(days_ago(hours / 24), layer=layer)][-limit:]


@router.get("/heat")
def heat(new: bool = True, limit: int = Query(20000, le=60000)) -> dict:
    """VIIRS hot spots of the last day. ``new`` hides places that burn every night."""
    pts = feeds.HEAT.pts
    rows = []
    if len(pts):
        order = (-pts[:, 2]).argsort()
        for i in order:
            la, lo, frp, t = pts[i]
            if new and feeds.HEAT.days_hot(la, lo, datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d")) >= 2:
                continue
            rows.append([round(float(la), 3), round(float(lo), 3), round(float(frp), 1), int(t)])
            if len(rows) >= limit:
                break
    return {"points": rows, "days_of_memory": feeds.HEAT.history_days}


@router.get("/jam")
def jam() -> dict:
    """GPS interference as hexagons."""
    import h3

    j = hub().jam
    fs = []
    for c in j["cells"]:
        ring = [[lo, la] for la, lo in h3.cell_to_boundary(c["hex"])]
        if max(p[0] for p in ring) - min(p[0] for p in ring) > 180:
            continue
        fs.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [[*ring, ring[0]]]},
                "properties": {k: c[k] for k in ("share", "bad", "good")},
            }
        )
    return {"type": "FeatureCollection", "features": fs, "date": j["date"], "source": "gpsjam.org"}


@router.get("/fleet")
def fleet_list() -> dict:
    return {"ships": hub().ships, "source": "USNI News Fleet and Marine Tracker", "note": "Reported regions, not live positions."}


# ------------------------------------------------------------------ any point, watch zones, satellites


@router.get("/point")
def point(
    lat: float = Query(ge=-90, le=90), lon: float = Query(ge=-180, le=180), radius_km: float = Query(100, gt=0, le=1000)
) -> dict:
    """Everything Oracle knows around one point right now."""
    h = hub()
    km = lambda la, lo: distance_km(lat, lon, la, lo)  # noqa: E731
    pts = feeds.HEAT.pts
    hot = []
    if len(pts):
        box = pts[abs(pts[:, 0] - lat) < radius_km / 111]
        hot = [p for p in box if km(p[0], p[1]) <= radius_km]
    past = [s for s in h.db.signals(days_ago(14)) if km(s.lat, s.lon) <= radius_km]
    past.sort(key=lambda s: (s.severity, s.time), reverse=True)
    return {
        "lat": lat,
        "lon": lon,
        "radius_km": radius_km,
        "place": near(lat, lon)[0],
        "sun": round(passes.sun_elevation(lat, lon, datetime.now(timezone.utc)), 1),
        "situations": [
            {"id": s.id, "title": s.title, "layer": s.layer, "score": round(s.score, 2), "km": round(km(s.lat, s.lon))}
            for s in h.situations
            if km(s.lat, s.lon) <= radius_km
        ][:12],
        "aircraft": sorted(
            (
                {**a, "km": round(km(a["lat"], a["lon"]))}
                for a in h.air.snapshot()
                if km(a["lat"], a["lon"]) <= max(radius_km, 250)
            ),
            key=lambda a: a["km"],
        )[:15],
        "ships": sum(km(a["lat"], a["lon"]) <= radius_km for a in h.sea.snapshot()),
        "fleet": [f["name"] for f in h.ships if km(f["lat"], f["lon"]) <= f["radius_km"]],
        "heat": {"n": len(hot), "max_mw": round(max((float(p[2]) for p in hot), default=0))},
        "jam": max((c["share"] for c in h.jam["cells"] if km(c["lat"], c["lon"]) <= 60), default=0.0),
        "history": [
            {"title": s.title, "layer": s.layer, "time": s.time.isoformat(timespec="minutes"), "url": s.url, "source": s.source}
            for s in past[:12]
        ],
        "n_history": len(past),
    }


@router.get("/eyes")
def eyes(lat: float = Query(ge=-90, le=90), lon: float = Query(ge=-180, le=180)) -> dict:
    """The time machine: every sub-metre view of a point, view-only and downloadable, by date."""
    from ..server import encode_spec
    from ..sources.wayback import ATTRIBUTION, versions
    from .sharp import shots

    with ThreadPoolExecutor(2) as pool:
        fw, fs = pool.submit(versions, round(lat, 4), round(lon, 4)), pool.submit(shots, lat, lon)
        views, errors = [], []
        try:
            for v in fw.result():
                views.append({"date": v.get("captured") or v["date"], "dated": bool(v.get("captured")), "gsd": v.get("resolution"), "source": "Esri Wayback", "platform": v.get("provider") or v.get("sensor"),
                              "tiles": v["tiles"], "attribution": ATTRIBUTION, "yolo": False})  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - one archive down must not hide the other
            errors.append(f"wayback: {type(exc).__name__}")
        try:
            for s in fs.result():
                sc = s["scene"]
                views.append({"date": s["date"], "dated": True, "gsd": s["gsd"], "source": s["source"], "platform": s["platform"], "tiles": None, "spec": encode_spec(sc.render),
                              "bounds": sc.bbox, "attribution": s["attribution"], "yolo": True, "scene": sc.to_dict()})  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            errors.append(f"open archives: {type(exc).__name__}")
    views.sort(key=lambda v: v["date"])
    return {"lat": lat, "lon": lon, "views": views, "errors": errors}


@router.get("/satellites")
def satellites() -> dict:
    """Free imaging satellites: ground tracks for the next hour and a half."""
    return passes.ground_tracks()


class ZoneBody(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    radius_km: float = Field(100, gt=0, le=2000)
    name: str = Field("", max_length=80)


@router.get("/zones")
def zones() -> dict:
    h = hub()
    al = watch.alerts(h)
    return {
        "zones": [
            {**{k: v for k, v in z.items() if k != "seen"}, "alerts": sum(a["zone"] == z["id"] for a in al)}
            for z in watch.zones(h)
        ],
        "alerts": al[:100],
    }


@router.post("/zones")
def add_zone(body: ZoneBody) -> dict:
    try:
        z = watch.add(hub(), body.lat, body.lon, body.radius_km, body.name.strip())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    return {k: v for k, v in z.items() if k != "seen"}


@router.delete("/zones/{zid}")
def drop_zone(zid: str) -> dict:
    if not watch.remove(hub(), zid):
        raise HTTPException(404, "no such zone")
    return {"ok": True}


# ------------------------------------------------------------------ harbours


@router.get("/harbors")
def harbors() -> list[dict]:
    from ..berths import HARBORS

    return [{"name": h.name, "lat": h.lat, "lon": h.lon, "radius_km": h.radius_km} for h in HARBORS.values()]


class BerthBody(BaseModel):
    harbor: str
    months: float = 6


@router.post("/berths")
def start_berths(body: BerthBody) -> dict:
    from ..berths import census, find_harbor, remember

    h = find_harbor(body.harbor)
    if h is None:
        raise HTTPException(404, "unknown harbour; see /api/live/harbors")
    return {"job": jobs.submit("berths", lambda: remember(census(h, months=min(max(body.months, 1), 24))).to_dict())}


@router.get("/berths/{cid}/{date}.png")
def berth_image(cid: str, date: str, boxes: bool = True) -> Response:
    from ..berths import recall

    c = recall(cid)
    if c is None:
        raise HTTPException(404, "census expired; run it again")
    try:
        return Response(c.png(date, boxes), media_type="image/png", headers={"Cache-Control": "max-age=3600"})
    except (KeyError, ValueError, StopIteration):
        raise HTTPException(404, "no look on that date") from None


# ------------------------------------------------------------------ replay


@router.get("/timeline")
def timeline(hours: float = Query(48, gt=0, le=1080)) -> dict:
    t0 = time.time() - hours * 3600
    db = hub().db
    return {"movers": db.frame_times("movers", t0), "situations": db.frame_times("situations", t0)}


@router.get("/replay")
def replay(t: float) -> dict:
    """The picture as Oracle had it at a moment (unix time)."""
    db = hub().db
    m, s = db.frame_at("movers", t, 900), db.frame_at("situations", t, 6 * 3600)
    keys = ("id", "call", "type", "role", "lat", "lon", "track", "kt", "alt_ft")
    return {
        "t": t,
        "movers_at": m[0] if m else None,
        "aircraft": [dict(zip(keys, r, strict=True), mil=True) for r in m[1]] if m else [],
        "situations_at": s[0] if s else None,
        "situations": s[1] if s else [],
    }
