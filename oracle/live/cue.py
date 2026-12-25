"""Tip and cue: a situation tips, free satellites are cued, and the look comes back as evidence.

For each situation worth checking, Oracle picks what could actually show it at 10 m:

  fire, strike, explosion, flood  -> before/after change detection (Sentinel-2, or radar
                                     through cloud and at night)
  shipping incident               -> ships in the area, from Sentinel-1/2
  naval, in port                  -> harbour census (``oracle.berths``)

Outcomes: *confirmed* (the ground changed more than this place ever does by itself, and it
is still so in the next image), *likely* (the same, one image so far), *nothing* (looked, and
nothing beats the controls: a drone strike often leaves less than one 10 m pixel), or
*waiting* (no usable image since, with the next pass time). See ``oracle.live.verify``.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta

from ..config import CACHE_DIR
from ..geo import AOI
from .model import now

LAND = {"conflict", "disaster", "fire", "flood", "quake", "volcano", "unrest"}
SEA = {"maritime", "naval"}
MAX_RADIUS = 60.0
RETRY_S = 3 * 3600


def focus(s) -> tuple[float, float, float, str]:
    """Where exactly to look: at fresh heat if there is any, else the place itself."""
    for x in s.sensors:
        if x.get("kind") == "heat" and x.get("points"):
            top = x["points"][0]
            return top["lat"], top["lon"], 3.0, "centred on the strongest new hot spot"
    if s.layer in SEA:
        return s.lat, s.lon, min(max(s.radius_km, 8), 18), "around the reported position"
    if s.layer in ("fire", "flood", "disaster"):
        return s.lat, s.lon, 6.0, "around the reported position"
    return s.lat, s.lon, 5.0, "around the reported position (the exact site isn't known)"


def watchable(s) -> bool:
    return s.layer in LAND | SEA and s.radius_km <= MAX_RADIUS and s.layer != "naval"


def next_target(hub, top: int = 10):
    """The best situation nobody has looked at lately."""
    with hub.lock:
        sits = [s for s in hub.situations[:40] if watchable(s)][:top]
    # Claims the Skeptic shook go first: a picture settles them, and a sound claim can wait.
    sits.sort(key=lambda s: (s.doubt or {}).get("verdict") != "shaky")
    for s in sits:
        im = s.imagery
        if im is None:
            return s
        if im.get("status") in ("waiting", "likely") and time.time() > im.get("retry_at", 0):
            return s
    return None


def failed(s, exc: Exception) -> dict:
    lat, lon, r, how = focus(s)
    return _look(s, lat, lon, r, how, status="waiting", text=f"No usable image yet ({exc}).", passes=_passes(lat, lon))


def _passes(lat: float, lon: float) -> dict:
    try:
        from ..passes import next_looks

        return {k: v for k, v in next_looks(lat, lon, 8).items() if v}
    except Exception:  # noqa: BLE001 - orbits unavailable offline
        return {}


def _look(s, lat, lon, r, how, **kw) -> dict:
    return {
        "key": f"{s.id}:{kw.get('scene_id') or 'wait'}", "lat": round(lat, 5), "lon": round(lon, 5), "radius_km": r, "how": how,
        "at": now().isoformat(timespec="minutes"), "retry_at": time.time() + RETRY_S, **kw,
    }  # fmt: skip


def look(s, at: datetime | None = None) -> dict:
    """``at`` looks as of a past date (for validation); default is now."""
    lat, lon, r, how = focus(s)
    if s.layer in SEA:
        return _ships(s, lat, lon, r, how)
    return _change(s, lat, lon, r, how, at)


def sharpen(s, im: dict) -> dict | None:
    """The sharpest free picture of the same spot, with YOLO's count of what stands there."""
    if s.radius_km > 30 or im.get("lat") is None:
        return None
    from .sharp import dossier

    return dossier(im["lat"], im["lon"])


def _change(s, lat, lon, r, how, at: datetime | None = None) -> dict:
    """Permutation-tested change (``verify``): optical first, radar for floods."""
    from ..imagery import NoData
    from .verify import verify

    aoi = AOI.from_point(lat, lon, r, s.place)
    until = at or now()
    event = s.first - timedelta(hours=3)
    tried: list[str] = []
    best = None
    for source in ["sentinel-1", "sentinel-2"] if s.layer == "flood" else ["sentinel-2"]:
        try:
            v = verify(aoi, s.layer, event, until, source)
        except NoData as exc:
            tried.append(str(exc))
            continue
        if best is None or (v.seen and not best.seen):
            best = v
        if v.seen:
            break
    if best is None:
        text = "No verdict yet: " + "; ".join(tried) + "."
        return _look(s, lat, lon, r, how, status="waiting", text=text, passes=_passes(lat, lon))
    rid = save_images(best)
    status, text = _verdict(best)
    return _look(
        s, lat, lon, r, how, status=status, text=text, scene_id=best.after.id, source=best.source, change_id=rid, time=best.after.datetime.isoformat(timespec="minutes"),
        before=[b.date for b in best.before], clear=round(best.clear, 2), bbox=[round(v, 5) for v in aoi.bbox], regions=[b for f in best.seen for b in f.blobs][:8],
        test=[{"kind": f.kind, "area_ha": f.area_ha, "controls_ha": f.controls_ha, "seasonal_ha": f.seasonal_ha, "persists": f.persists, "seen": f.seen} for f in best.findings],
        passes=_passes(lat, lon) if status in ("likely", "nothing") else {},
    )  # fmt: skip


def _verdict(v) -> tuple[str, str]:
    """-> (confirmed | likely | nothing, one plain sentence)."""
    from .verify import NAMES

    sat = "Sentinel-2" if v.source == "sentinel-2" else "Sentinel-1 radar"
    head = f"{sat}, {v.after.datetime:%d %b %H:%M} UTC"
    n = len(v.before)
    if not v.seen:
        big = max(v.findings, key=lambda f: f.area_ha)
        season = max(v.findings, key=lambda f: f.seasonal_ha or 0)
        if (season.seasonal_ha or 0) >= 0.5:
            why = f"{season.seasonal_ha:g} ha of {NAMES[season.kind]}, but it looked the same in these weeks of earlier years: the season, not the event"
        elif big.area_ha >= 0.5 and big.persists is False:
            why = f"{big.area_ha:g} ha looked different, but it was gone in the next image (smoke, cloud or shadow)"
        elif big.area_ha >= 0.5:
            why = f"{big.area_ha:g} ha looks different, but this place changes that much on ordinary days (up to {max(big.controls_ha):g} ha)"
        else:
            why = "nothing changed that wasn't changing before; damage under about 50 m doesn't show at 10 m"
        return "nothing", f"{head}: {why}. {v.clear:.0%} of the area was visible."
    parts = " and ".join(f"{f.area_ha:g} ha of {NAMES[f.kind]}" for f in sorted(v.seen, key=lambda f: -f.area_ha))
    worst = max(max(f.controls_ha) for f in v.seen)
    sure = any(f.persists for f in v.seen)
    checked = all(f.seasonal_ha is not None for f in v.seen)
    season = ", and it isn't there at this time of year in earlier years" if checked else "; no clear image from this season in earlier years to compare"
    tail = "still there in the next image" if sure else "one image so far, a second would confirm it"
    return (
        ("confirmed" if sure else "likely"),
        f"{head}: {parts}, {tail}. The {n} images before it never showed more than {worst:g} ha{season}. The image can't say what caused it.",
    )


def save_images(v) -> str:
    """Before, after and the changed pixels, on disk, so a dossier keeps its pictures."""
    return _save(f"{v.after.id}|{v.grid.bounds}|{v.before[0].id}", v.before_rgb, v.after_rgb, v.mask)


def save_blast(b) -> str:
    """The blast radar's pictures: averaged radar before and after, damage outlined."""
    from ..blast import picture

    before, after = picture(b)
    return _save(f"blast|{b.grid.bounds}|{b.event}|{b.after[-1]}", before, after, b.mask)


def _save(key: str, before, after, mask) -> str:
    import hashlib

    import numpy as np
    from PIL import Image
    from scipy import ndimage

    rid = hashlib.sha1(key.encode()).hexdigest()[:16]
    d = CACHE_DIR / "looks"
    d.mkdir(parents=True, exist_ok=True)
    h, w = mask.shape
    up = max(1, 1000 // max(w, h))
    for which, rgb in (("before", before), ("after", after)):
        im = Image.fromarray(np.asarray(rgb)[..., :3].astype(np.uint8))
        im.resize((w * up, h * up), Image.Resampling.BICUBIC).save(d / f"{rid}_{which}.jpg", quality=88)
    m = np.kron(mask, np.ones((up, up), bool))
    edge = m & ~ndimage.binary_erosion(m, iterations=2)
    o = np.zeros((*m.shape, 4), np.uint8)
    o[m] = (255, 82, 82, 60)
    o[edge] = (255, 82, 82, 255)
    Image.fromarray(o).save(d / f"{rid}_overlay.png")
    return rid


def image_path(change_id: str, which: str):
    p = CACHE_DIR / "looks" / f"{change_id}_{which}.{'png' if which == 'overlay' else 'jpg'}"
    return p if change_id.isalnum() and p.exists() else None


def _ships(s, lat, lon, r, how) -> dict:
    from ..detect import detect_ships
    from ..imagery import NoData
    from ..search import search

    aoi = AOI.from_point(lat, lon, r, s.place)
    end = datetime.now(s.first.tzinfo)
    scenes = search(
        aoi,
        s.first - timedelta(days=1),
        end,
        sources=["sentinel-1", "sentinel-2"],
        max_cloud=30,
        limit=10,
        sort="date",
        min_coverage=0.3,
    ).scenes
    for sc in scenes[:3]:
        try:
            res = detect_ships(sc, aoi)
        except (NoData, ValueError):
            continue
        ships = res.detections
        big = [x for x in ships if (getattr(x, "length_m", None) or 0) >= 100]
        return _look(
            s, lat, lon, r, how, status="context", scene_id=sc.id, source=sc.source, time=sc.datetime.isoformat(timespec="minutes"),
            bbox=[round(v, 5) for v in aoi.bbox], ships=[{"lat": round(x.lat, 5), "lon": round(x.lon, 5), "length_m": round(getattr(x, "length_m", 0) or 0)} for x in list(ships)[:200]],
            text=f"{sc.platform or sc.source}, {sc.datetime:%d %b %H:%M} UTC: {len(ships)} ships within {r:.0f} km, {len(big)} longer than 100 m. Which one was involved can't be told from this.",
        )  # fmt: skip
    return _look(
        s, lat, lon, r, how, status="waiting", text="No image of these waters since it was reported.", passes=_passes(lat, lon)
    )
