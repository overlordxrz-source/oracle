"""JSON API of the live world."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from .. import jobs, passes
from ..gazetteer import distance_km, near
from . import cue, feeds, movers, watch, waters
from .db import days_ago
from .hub import hub

MAX_CLIP = 400_000_000
router = APIRouter(prefix="/api/live", tags=["live"])


@router.get("/world")
def world(limit: int = Query(60, le=300)) -> dict:
    return hub().world(limit)


@router.get("/flash")
def flash_board() -> dict:
    """Crystal's opening line: where people bet on force, and the top of the live picture."""
    from . import flashpoint

    h = hub()
    top = [{"id": s.id, "title": s.title, "place": s.place, "outlets": s.outlets, "lat": s.lat, "lon": s.lon} for s in h.situations[:5]]
    return {"board": flashpoint.board(h), "top": top}


@router.get("/flash/{country}")
def flash_country(country: str) -> dict:
    """Is it about to happen there, or only talk? 10-25 s."""
    from . import flashpoint

    try:
        return flashpoint.assess(hub(), country)
    except KeyError as exc:
        raise HTTPException(404, str(exc.args[0])) from None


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


@router.get("/overflight")
def overflight(t: datetime, lat: float = Query(ge=-85, le=85), lon: float = Query(ge=-180, le=180), family: str = "sentinel-2") -> dict:
    """The crossing that took a picture: the family's satellite nearest to the place around that time."""
    t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    if abs((datetime.now(timezone.utc) - t).days) > 14:
        raise HTTPException(404, "orbits are only known well enough for the last two weeks")
    d = passes.ground_tracks(minutes=16, step_s=10, start=t - timedelta(minutes=8))
    best = None
    for s in d["satellites"]:
        if s["family"] == family:
            km, i = min((distance_km(lat, lon, la, lo), i) for i, (lo, la) in enumerate(s["path"]))
            if best is None or km < best[0]:
                best = (km, i, s)
    if best is None or best[0] > best[2]["swath_km"] / 2 + best[2]["offset_km"] + 60:
        raise HTTPException(404, "no crossing of that satellite near this place then")
    _, i, s = best
    a = max(i - 24, 0)
    return {"time": d["start"] + i * d["step_s"], "satellite": {**s, "path": s["path"][a : i + 25]}}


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


# ------------------------------------------------------------------ tripwire, dark ships, blast radar, night shift


@router.get("/tripwire")
def tripwire_now() -> dict:
    """Chance of 25 / 100 / 400 deaths in two weeks per hotspot, what is off normal, and the model's score sheet."""
    from . import tripwire

    return _fresh("tripwire", 600, tripwire.assess)


_memo: dict[str, tuple[float, dict]] = {}


def _fresh(key: str, ttl: float, fn) -> dict:
    t = time.time()
    if key not in _memo or t - _memo[key][0] > ttl:
        _memo[key] = (t, fn())
    return _memo[key][1]


@router.get("/waters")
def watched_waters() -> list[dict]:
    db = hub().db
    done = db.get("dark") or {}
    return [
        {"key": w.key, "name": w.name, "lat": w.lat, "lon": w.lon, "radius_km": w.radius_km, "why": w.why, "keyless": w.keyless, "last": done.get(w.key)}
        for w in waters.WATERS.values()
    ]


@router.post("/waters/{key}")
def hunt_dark(key: str, passes: int = Query(1, ge=1, le=4)) -> dict:
    if key not in waters.WATERS:
        raise HTTPException(404, "unknown water; see /api/live/waters")
    return {"job": jobs.submit("dark", waters.hunt_water, hub().db, key, passes)}


class BlastBody(BaseModel):
    lat: float = Field(ge=-80, le=80)
    lon: float = Field(ge=-180, le=180)
    date: datetime
    radius_km: float = Field(2.0, ge=0.5, le=4)


@router.post("/blast")
def blast_radar(body: BlastBody) -> dict:
    """Which buildings changed for good after a date, by radar."""
    when = body.date if body.date.tzinfo else body.date.replace(tzinfo=timezone.utc)
    if when > datetime.now(timezone.utc):
        raise HTTPException(400, "that date hasn't happened yet")

    def run() -> dict:
        from ..blast import detect_damage
        from ..geo import AOI

        b = detect_damage(AOI.from_point(body.lat, body.lon, body.radius_km), when)
        return {**b.to_dict(), "id": cue.save_blast(b)}

    return {"job": jobs.submit("blast", run)}


@router.post("/clip")
async def clip_check(
    request: Request, name: str = Query(max_length=200), lat: float | None = Query(None, ge=-85, le=85), lon: float | None = Query(None, ge=-180, le=180),
    when: datetime | None = None, exact: bool = True, shadow: float | None = Query(None, gt=0, le=60),
) -> dict:  # fmt: skip
    """Check a photo or video (the raw request body) against its claimed place and time."""
    import tempfile
    from pathlib import Path

    from .. import clip

    ext = Path(name).suffix.lower()
    if ext not in clip.VIDEO | {".jpg", ".jpeg", ".png", ".webp", ".heic", ".tif", ".tiff"}:
        raise HTTPException(400, "not a photo or video I can read")
    size = 0
    with tempfile.NamedTemporaryFile(prefix="oracle-clip-", suffix=ext, delete=False) as f:
        path = Path(f.name)
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_CLIP:
                break
            f.write(chunk)
    if not size or size > MAX_CLIP:
        path.unlink(missing_ok=True)
        raise HTTPException(413 if size else 400, "too big: 400 MB at most" if size else "empty file")
    t = when if when is None or when.tzinfo else when.replace(tzinfo=timezone.utc)

    def run() -> dict:
        try:
            return clip.check(path, lat, lon, t, exact, shadow).to_dict() | {"thumb": clip.thumb(path)}
        finally:
            path.unlink(missing_ok=True)  # the footage itself is never kept

    return {"job": jobs.submit("clip", run)}


@router.get("/night")
def nights() -> dict:
    h = hub()
    return {"nights": h.db.get("nights") or [], "working": h.shift, "hour": 5}


@router.post("/night")
def night_now() -> dict:
    h = hub()
    if h.shift:
        raise HTTPException(409, "the night analyst is already working")
    return {"job": jobs.submit("night", h.run_shift)}


# ------------------------------------------------------------------ shockwave, pulse, ripple, odds, black box


class ListenBody(BaseModel):
    lat: float = Field(ge=-85, le=85)
    lon: float = Field(ge=-180, le=180)
    time: datetime
    minutes: float = Field(10, ge=1, le=90)
    search_km: float = Field(60, ge=10, le=150)


@router.post("/listen")
def listen_for_blast(body: ListenBody) -> dict:
    """Did seismometers feel a sudden shock near here around this time? Where, when, how strong?"""
    from ..shockwave import listen

    t = body.time if body.time.tzinfo else body.time.replace(tzinfo=timezone.utc)
    if t > datetime.now(timezone.utc):
        raise HTTPException(400, "that time hasn't happened yet")
    return {"job": jobs.submit("listen", lambda: listen(body.lat, body.lon, t, body.minutes, body.search_km).to_dict())}


class PulseBody(BaseModel):
    country: str = Field(min_length=2, max_length=60, pattern=r"^[A-Za-z _'().-]+$")
    years: int = Field(5, ge=2, le=8)


@router.post("/pulse")
def pulse_country(body: PulseBody) -> dict:
    """Every steady industrial heat source in a country: running, or gone cold and since when."""
    from ..pulse import assess

    return {"job": jobs.submit("pulse", lambda: assess(body.country, body.years))}


@router.get("/ripple")
def ripple_now(kind: str = Query("all", pattern="^(all|tankers|containers)$")) -> dict:
    """Straits running far from their own normal, and which others have moved with them."""
    from . import ripple

    return _fresh(f"ripple:{kind}", 3600, lambda: ripple.assess(kind))


@router.get("/odds")
def odds_board() -> dict:
    from . import odds

    return odds.board(hub())


@router.post("/odds/{qid}")
def odds_forecast(qid: str) -> dict:
    """Oracle's own probability, made without seeing the market's, then sealed next to it."""
    from . import odds

    h = hub()
    q = next((q for q in (h.db.get("odds") or {}).get("questions", []) if q["id"] == qid), None)
    if q is None:
        raise HTTPException(404, "that question isn't on the board")
    if not 0.02 < q["p"] < 0.98:
        raise HTTPException(409, "that question is as good as settled; a forecast now would prove nothing")
    return {"job": jobs.submit("odds", odds.forecast, h, q)}


@router.get("/blackbox")
def blackbox_state(check: bool = False) -> dict:
    box = hub().box
    return box.head() | ({"check": box.verify()} if check else {})


@router.get("/blackbox/at")
def blackbox_at(t: datetime, hours: float = Query(48, gt=0, le=720), limit: int = Query(300, ge=1, le=2000)) -> dict:
    """The world as Oracle knew it at a moment: nothing that arrived later, nothing revised later."""
    when = (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()
    box = hub().box
    sits = box.as_of(when, when - hours * 3600, "situation")
    sigs = box.as_of(when, when - hours * 3600, "signal")
    strip = lambda e: {**e["data"], "ref": e["ref"], "rev": e["rev"], "known_ms": e["known_ms"], "event_ms": e["event_ms"]}  # noqa: E731
    sits.sort(key=lambda e: -(e["data"]["severity"] * e["data"]["confidence"]))
    return {**box.head(), "at": when, "situations": [strip(e) for e in sits[:limit]], "signals": len(sigs)}


# ------------------------------------------------------------------ slow senses: orbits, radar noise, plumes, rules


@router.get("/sense/{name}")
def sense(name: str = PathParam(pattern="^(orbits|radar|plumes|loop)$")) -> dict:
    """The latest answer of one slow sense. `at` is null until its first run has finished."""
    from . import crucible, senses

    d = senses.latest(hub(), name)
    return d | crucible.board() if name == "loop" and not d.get("at") else d  # the rules ship with Oracle


@router.post("/sense/{name}")
def sense_now(name: str = PathParam(pattern="^(orbits|radar|plumes|loop)$")) -> dict:
    from . import senses

    return {"job": jobs.submit(name, senses.run, hub(), name)}


class LaunchBody(BaseModel):
    pad: str = Field(pattern="^[a-z]{3,20}$")
    time: datetime
    minutes: float = Field(9, ge=2, le=40)


@router.get("/pads")
def launch_pads() -> list[dict]:
    from ..launch import PADS

    return [{"key": k, "name": p[0], "lat": p[1], "lon": p[2]} for k, p in PADS.items()]


@router.post("/launch")
def look_for_launch(body: LaunchBody) -> dict:
    """Did a weather satellite see a rocket leave this place just after this time?"""
    from .. import launch as L

    if body.pad not in L.PADS:
        raise HTTPException(404, "no weather satellite watch for that place")
    t = body.time if body.time.tzinfo else body.time.replace(tzinfo=timezone.utc)
    if t > datetime.now(timezone.utc) - timedelta(minutes=8):
        raise HTTPException(400, "give the pictures about ten minutes to arrive")

    def go() -> dict:
        got = [p.dict() for p in L.look(body.pad, t - timedelta(minutes=1), t + timedelta(minutes=body.minutes)) if L.believable(p)]
        return {"pad": L.PADS[body.pad][0], "lat": L.PADS[body.pad][1], "lon": L.PADS[body.pad][2], "plumes": got}

    return {"job": jobs.submit("launch", go)}


class EarBody(BaseModel):
    lat: float = Field(ge=-85, le=85)
    lon: float = Field(ge=-180, le=180)
    time: datetime
    slack: float = Field(3, ge=1, le=45)


@router.post("/ear")
def ear_confirm(body: EarBody) -> dict:
    """Was this blast also heard through the air, by microphone arrays hundreds of km away?"""
    from ..ear import confirm

    t = body.time if body.time.tzinfo else body.time.replace(tzinfo=timezone.utc)
    return {"job": jobs.submit("ear", lambda: confirm(body.lat, body.lon, t, body.slack))}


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
