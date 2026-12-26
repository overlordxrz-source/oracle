"""The sharpest free picture of a place, and what stands on it.

Free imagery trades sharpness against freshness, so Oracle always shows both and dates both:

  sharpest   drone and aircraft scenes (2-10 cm), Maxar releases (30-50 cm), US aerial
             surveys (60 cm), Esri Wayback (30-60 cm, view only); months to years old
  freshest   Sentinel-2 (10 m, days old), super-resolved to 2.5 m when the AI extra is in

On sub-metre scenes YOLO counts what is there: aircraft, ships, vehicles, storage tanks,
helicopters. That is the site's *order of battle on that date*, not today's. With two
sharp dates it also reports what arrived and what left.
"""

from __future__ import annotations

import hashlib
import io
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from PIL import Image, ImageDraw

from ..config import CACHE_DIR
from ..geo import AOI
from ..imagery import NoData
from ..models import Scene

SUBMETRE = ["openaerialmap", "maxar", "naip"]
UTC = timezone.utc
COLOURS = {
    "aircraft": "#ff5c5c", "helicopter": "#ff9d5c", "vessel": "#5cc8ff", "large-vehicle": "#ffd75c", "vehicle": "#d9ff5c", "storage-tank": "#c09cff",
}  # fmt: skip


def shots(lat: float, lon: float, radius_km: float = 1.5, limit: int = 12) -> list[dict]:
    """Every sub-metre free scene over a point, sharpest first, one per date and source."""
    from ..search import search

    aoi = AOI.from_point(lat, lon, radius_km)
    now = datetime.now(UTC)
    found = search(aoi, datetime(2010, 1, 1, tzinfo=UTC), now, sources=SUBMETRE, limit=40, sort="resolution").scenes
    out, seen = [], set()
    for s in sorted(found, key=lambda s: (round(s.gsd, 1), -s.datetime.timestamp())):
        inside = s.bbox[0] <= lon <= s.bbox[2] and s.bbox[1] <= lat <= s.bbox[3]
        key = (s.source, s.date)
        if key in seen or not (inside or s.extra.get("coverage", 0) > 0.3):
            continue
        seen.add(key)
        out.append({"scene": s, "gsd": s.gsd, "date": s.date, "age_days": (now - s.datetime).days, "source": s.source, "platform": s.platform,
                    "coverage": s.extra.get("coverage"), "license": s.license, "attribution": s.attribution})  # fmt: skip
        if len(out) >= limit:
            break
    return out


def wayback(lat: float, lon: float) -> dict | None:
    """The best Esri view here and when it was really taken (their basemap hides the date)."""
    from ..sources.wayback import versions

    try:
        vs = versions(round(lat, 4), round(lon, 4), max_versions=3)
    except Exception:  # noqa: BLE001
        return None
    dated = [v for v in vs if v.get("captured") or v.get("date")]
    return dated[0] if dated else (vs[0] if vs else None)


def pick(cands: list[dict]) -> dict | None:
    """Sharp enough for YOLO, and among those the newest within a factor two of the sharpest."""
    usable = [c for c in cands if c["gsd"] <= 1.0]
    if not usable:
        return None
    best = max(min(c["gsd"] for c in usable), 0.3)  # below 30 cm extra sharpness buys no detections
    return min((c for c in usable if c["gsd"] <= 2 * best), key=lambda c: c["age_days"])


def census(scene: Scene, lat: float, lon: float, radius_km: float = 0.75, watch: Callable | None = None, cars: bool = True) -> dict:
    """Run YOLO over a sharp scene and save the picture, plain and with boxes.

    ``watch(scene, aoi)`` may return a listener that hears about boxes while YOLO works."""
    from ..imagery import Grid, colorize, read_render
    from ..objdet import DetectorUnavailable, detect_objects

    aoi = AOI.from_point(lat, lon, radius_km)
    err, obs = "", []
    try:
        obs = detect_objects(scene, aoi, vehicles=cars and scene.gsd <= 0.35 and radius_km <= 0.8, on=watch(scene, aoi) if watch else None)
    except DetectorUnavailable as exc:
        err = str(exc)
    grid = Grid.for_aoi(aoi, max(scene.gsd, 0.3), max_pixels=2400)
    rgba = colorize(scene.render, read_render(scene.render, grid))
    seen = float((rgba[..., 3] > 0).mean())
    plain = Image.fromarray(rgba).convert("RGB")
    rid = "s" + hashlib.sha1(f"{scene.id}|{lat:.4f}|{lon:.4f}|{radius_km}".encode()).hexdigest()[:16]
    d = CACHE_DIR / "looks"
    d.mkdir(parents=True, exist_ok=True)
    plain.save(d / f"{rid}_before.jpg", quality=90)
    draw = ImageDraw.Draw(plain)
    from pyproj import Transformer

    tr = Transformer.from_crs(4326, grid.crs, always_xy=True)
    inv = ~grid.transform
    for o in obs:
        ring = o.polygon or []
        pts = [inv * tr.transform(x, y) for x, y in ring]
        if len(pts) >= 3:
            draw.line([*pts, pts[0]], fill=COLOURS.get(o.cls, "#ffffff"), width=4 if o.cls != "vehicle" else 2)
    plain.save(d / f"{rid}_after.jpg", quality=90)
    counts = Counter(o.cls for o in obs)
    return {
        "id": rid, "date": scene.date, "gsd": scene.gsd, "source": scene.source, "platform": scene.platform, "scene_id": scene.id,
        "license": scene.license, "attribution": scene.attribution, "counts": dict(counts.most_common()), "seen": round(seen, 2), "note": err,
        "objects": [{"cls": o.cls, "lat": round(o.lat, 6), "lon": round(o.lon, 6), "conf": round(o.confidence, 2), "length_m": round(o.length_m or 0, 1)}
                    for o in sorted(obs, key=lambda o: -o.confidence)[:400]],
        "radius_km": radius_km,
    }  # fmt: skip


def dossier(lat: float, lon: float, detect: bool = True, compare: bool = True, watch: Callable | None = None, cars: bool = True) -> dict:
    """Sharpest free look at a point: what exists, what it shows, and what changed between dates."""
    with ThreadPoolExecutor(2) as pool:
        fs, fw = pool.submit(shots, lat, lon), pool.submit(wayback, lat, lon)
        cands, wb = fs.result(), fw.result()
    out: dict = {
        "lat": lat, "lon": lon, "wayback": wb,
        "shots": [{**{k: v for k, v in c.items() if k != "scene"}, "scene": c["scene"].to_dict()} for c in cands],
        "census": None, "earlier": None,
    }  # fmt: skip
    main = pick(cands)
    a = None
    while detect and main is not None:  # a footprint can cover a point its pixels don't
        try:
            a = census(main["scene"], lat, lon, watch=watch, cars=cars)
            if a["seen"] > 0.35:
                break
        except NoData:
            pass
        cands = [c for c in cands if c is not main]
        main, a = pick(cands), None
    if main is None:
        out["text"] = "No free sub-metre scene can be downloaded here" + (
            f"; the sharpest view is Esri's, taken {wb.get('captured') or wb.get('date')}." if wb else "."
        )
        return out
    if not detect:
        out["text"] = f"Sharpest free scene: {main['gsd']:.2f} m per pixel, {main['date']} ({main['source']})."
        return out
    out["census"] = a
    out["text"] = describe(a, main["age_days"])
    other = [c for c in cands if c is not main and c["gsd"] <= 1.0 and abs(c["age_days"] - main["age_days"]) > 2]
    if compare and other and a["counts"]:
        try:
            b = census(min(other, key=lambda c: abs(c["gsd"] - main["gsd"]))["scene"], lat, lon, cars=cars)
        except NoData:
            b = None
        if b and b["seen"] > 0.6 and a["seen"] > 0.6:
            out["earlier"] = b
            diff = {k: a["counts"].get(k, 0) - b["counts"].get(k, 0) for k in {*a["counts"], *b["counts"]}}
            out["difference"] = {k: v for k, v in diff.items() if v}
    return out


NAMES = {
    "aircraft": "aircraft",
    "helicopter": "helicopters",
    "vessel": "ships and boats",
    "large-vehicle": "trucks and large vehicles",
    "vehicle": "cars",
    "storage-tank": "storage tanks",
}


def describe(c: dict, age_days: int) -> str:
    when = (
        f"{c['date']} ({age_days // 365} y {age_days % 365 // 30} mo ago)"
        if age_days > 365
        else f"{c['date']} ({age_days} days ago)"
    )
    head = f"{c['gsd']:.2f} m per pixel, {c['platform']}, {when}"
    if c["note"]:
        return f"{head}. Install the AI extra to count what's on it."
    if not set(c["counts"]) - {"other"}:
        return f"{head}: YOLO finds no aircraft, ships, vehicles or tanks within {c['radius_km'] * 1000:.0f} m."
    return f"{head}: YOLO counts " + ", ".join(f"{n} {NAMES.get(k, k)}" for k, n in c["counts"].items() if k != "other") + "."


def png_of(rid: str) -> bytes | None:
    p = CACHE_DIR / "looks" / f"{rid}_after.jpg"
    if not p.exists():
        return None
    b = io.BytesIO()
    Image.open(p).save(b, "PNG")
    return b.getvalue()
