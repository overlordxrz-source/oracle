"""Sweep: every big ship off a whole coast, from the newest free Sentinel-2 pictures.

Looking at 10 m detail everywhere would take an hour, so it goes in two passes. First each 110 km
picture is read at 20 m and searched for bright spots in open water. Then only those spots are read
again at full detail and must pass the ship detector on their own. Swell and surf are thrown out.

It finds hulls of about 90 m and up that were in open water at the moment of each picture, usually
a few days old. It can't name a ship, sees nothing under cloud, and leaves out ships at a quay.
"""

from __future__ import annotations

import re
import threading
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from scipy import ndimage

from .detect import Detection, detect_ships, hull_p
from .gazetteer import distance_km, gazetteer
from .geo import AOI
from .imagery import Grid, NoData, read_href
from .models import Scene

COARSE_M = 20.0
MIN_LEN_M = 90.0
PER_TILE = 25  # full-detail checks per picture, longest first


@dataclass
class Hit:
    ship: Detection
    scene: Scene


@dataclass
class Sweep:
    name: str
    hits: list[Hit]
    scenes: list[Scene]  # pictures searched
    tiles: int  # tiles with open water in the area
    cloudy: int  # of those, no clear enough picture
    skipped: int  # not reached in time
    unchecked: int = 0
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


def country_box(cc: str, pad: float = 0.35) -> tuple[float, float, float, float] | None:
    """West, south, east, north around a country's towns; far islands and overseas parts left out."""
    g = gazetteer()
    i = np.array([k for k, c in enumerate(g.cc) if c == cc])
    if not i.size:
        return None
    la, lo = g.lat[i], g.lon[i]
    q = (1, 99) if i.size >= 100 else (0, 100)
    s, n = np.percentile(la, q)
    w, e = np.percentile(lo, q)
    return float(w) - pad, float(s) - pad, float(e) + pad, float(n) + pad


def area(where: str) -> AOI:
    """A country's box, a sea or strait's circle, or 40 km around anything smaller."""
    m = _COORD.fullmatch(where.strip())
    if m:
        return AOI.from_point(float(m[1]), float(m[2]), 40, where)
    g = gazetteer()
    p = g.find(where) or g.locate(where)
    if p is None:
        from .geo import geocode

        a = geocode(where, 5)
        return AOI.from_point(*a.center, 40, where)
    if p.kind == "country":
        cc = next((k for k, v in g.countries.items() if v == p.name), None)
        box = country_box(cc) if cc else None
        if box:
            return AOI(box, p.name)
    return AOI.from_point(p.lat, p.lon, min(max(p.radius_km, 40), 350), p.name)


_ONE = threading.Lock()  # pictures download side by side but are searched one by one, to keep memory down
STRIP = 512

_COORD = re.compile(r"(-?\d{1,2}(?:\.\d+)?)\s*,\s*(-?\d{1,3}(?:\.\d+)?)")
_TILE = re.compile(r"T?(\d{1,2}[C-X][A-Z]{2})")


def pictures(aoi: AOI, days: float = 10, max_cloud: float = 40) -> tuple[dict[str, Scene], set[str]]:
    """Newest clear-enough picture of each tile, and every tile seen at all."""
    from .sources import SOURCES

    now = datetime.now(timezone.utc)
    best: dict[str, Scene] = {}
    seen: set[str] = set()
    for s in SOURCES["sentinel-2"].search(aoi, now - timedelta(days=days), now, limit=600):
        m = _TILE.search(s.id)
        if not m:
            continue
        seen.add(m[1])
        if (s.cloud_cover or 0) > max_cloud or (s.extra.get("nodata") or 0) > 60:
            continue
        if m[1] not in best or s.datetime > best[m[1]].datetime:
            best[m[1]] = s
    return best, seen


def _spots(scene: Scene, aoi: AOI) -> tuple[list[tuple[float, float, float]], float]:
    """(lat, lon, length) of lone bright spots in open water at 20 m, and the share of the picture that is water.

    A ship stands alone; small clouds, surf and sun glint come in fields. So a spot only counts where
    under 0.6% of the 2 km around it is bright.
    """
    b = scene.extra["bands"]
    w, s, e, n = scene.bbox
    aw, as_, ae, an = aoi.bbox
    box = (max(w, aw), max(s, as_), min(e, ae), min(n, an))
    if box[0] >= box[2] or box[1] >= box[3]:
        return [], 0.0
    g = Grid.for_aoi(AOI(box), COARSE_M, max_pixels=8000)
    scl = read_href(b["scl"], g, [1], Resampling.nearest)[0]
    imaged = scl > 0
    water = float((scl == 6).sum() / max(imaged.sum(), 1))
    if water < 0.02:
        return [], water
    nir = read_href(b["nir"], g, [1], light=True)[0]
    nir *= scene.extra.get("reflectance_scale", 1e-4)
    nir += scene.extra.get("reflectance_offset", 0.0)
    with _ONE:
        return lone_spots(nir, scl, g), water


def lone_spots(nir: np.ndarray, scl: np.ndarray, g: Grid) -> list[tuple[float, float, float]]:
    """``nir`` is used as working space and overwritten."""
    wet = scl == 6
    f = 16  # background: median of 320 m blocks, smoothed
    h, w = (nir.shape[0] // f) * f, (nir.shape[1] // f) * f
    if h < 4 * f or w < 4 * f:
        return []
    med, dev = np.empty((h // f, w // f), np.float32), np.empty((h // f, w // f), np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # blocks without water
        for r in range(0, h, STRIP):  # a strip at a time: whole pictures would need gigabytes of working copies
            t = slice(r, min(r + STRIP, h))
            blocks = np.where(wet[t, :w], nir[t, :w], np.nan).reshape(-1, f, w // f, f).swapaxes(1, 2).reshape(-1, w // f, f * f)
            q = slice(r // f, r // f + blocks.shape[0])
            med[q] = np.nanmedian(blocks, axis=2)
            dev[q] = 1.4826 * np.nanmedian(np.abs(blocks - med[q][..., None]), axis=2)
    if not np.isfinite(med).any():
        return []
    med = np.nan_to_num(med, nan=float(np.nanmedian(med)))
    dev = np.maximum(np.nan_to_num(dev, nan=0.01), 0.0012)
    up, hot = nir[:h, :w], np.empty((h, w), bool)
    for r in range(0, h, f):  # in place: height above the block's background
        t = slice(r, r + f)
        up[t] = np.nan_to_num(up[t] - np.repeat(med[r // f], f), nan=0.0)
        hot[t] = up[t] > np.maximum(10 * np.repeat(dev[r // f], f), 0.03)  # hulls, clouds, land and surf alike
    crowd = ndimage.uniform_filter(hot.astype(np.float32), int(2000 / g.res), mode="constant")
    lab, n = ndimage.label(hot, structure=np.ones((3, 3)))
    if not n:
        return []
    k = np.arange(1, n + 1)
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    k = k[(size >= 4) & (size <= 260)]
    if not k.size:
        return []
    y, x = np.array(ndimage.center_of_mass(hot, lab, k)).T
    ok = (crowd[y.astype(int), x.astype(int)] < 0.006) & (y > 4) & (x > 4) & (y < h - 5) & (x < w - 5)
    to_wgs = Transformer.from_crs(g.crs, 4326, always_xy=True)
    boxes = ndimage.find_objects(lab)
    peak = ndimage.maximum(up, lab, k)
    ok = ok & (peak > 0.05)
    out = []
    for i, yy, xx, pk in zip(k[ok], y[ok], x[ok], peak[ok], strict=True):
        sl = boxes[i - 1]
        long = g.res * float(np.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start))
        if 70 <= long <= 900:  # a wake can double it; full detail decides
            lon, lat = to_wgs.transform(*(g.transform @ (xx + 0.5, yy + 0.5)))
            out.append((float(pk), (round(lat, 5), round(lon, 5), round(long))))
    return [s for _, s in sorted(out, reverse=True)]  # brightest first: hulls outshine small clouds


def _verify(scene: Scene, spot: tuple[float, float, float]) -> Detection | None:
    try:
        r = detect_ships(scene, AOI.from_point(spot[0], spot[1], 1.5), min_length=MIN_LEN_M)
    except (NoData, ValueError):
        return None
    near = [d for d in r.detections if distance_km(d.lat, d.lon, spot[0], spot[1]) < 0.3]
    return max(near, key=lambda d: d.length_m, default=None)


def _near_town(s: Scene) -> bool:
    g = gazetteer()
    w, so, e, n = s.bbox
    return bool(((g.lat > so) & (g.lat < n) & (g.lon > w) & (g.lon < e)).any()) if len(g.names) else True


def sweep(where: str | AOI, days: float = 10, on: Callable[[str, dict], None] | None = None, budget_s: float = 60) -> Sweep:
    """``on(kind, data)`` hears about every picture read ("scan") and every ship confirmed ("ship")."""
    t0 = time.time()
    tell = on or (lambda kind, data: None)
    aoi = where if isinstance(where, AOI) else area(where)
    pics, seen = pictures(aoi, days)
    if not pics:
        raise NoData(f"no clear Sentinel-2 picture of {aoi.name or 'that area'} in the last {days:g} days")
    # coast before open ocean, newest first, so running out of time costs the least
    todo = sorted(pics.values(), key=lambda s: (not _near_town(s), -s.datetime.timestamp()))
    tell("plan", {"pictures": len(todo), "newest": max(s.datetime for s in todo)})
    hits: list[Hit] = []
    read: list[Scene] = []
    lock = threading.Lock()
    late = unchecked = 0

    def check(s: Scene, spot: tuple[float, float, float]) -> None:
        nonlocal unchecked
        if time.time() - t0 > budget_s + 15:
            with lock:
                unchecked += 1
            return
        d = _verify(s, spot)
        if d is None or (hull_p(d) or 0) < 0.3:
            return
        with lock:
            # neighbouring tiles overlap: the same hull in the same pass counts once
            if any(abs((h.scene.datetime - s.datetime).total_seconds()) < 180 and distance_km(h.ship.lat, h.ship.lon, d.lat, d.lon) < 0.4 for h in hits):
                return
            hits.append(Hit(d, s))
        tell("ship", {"hit": hits[-1]})

    checks = ThreadPoolExecutor(10)
    waiting: list = []

    def one(s: Scene) -> None:
        nonlocal late, unchecked
        if time.time() - t0 > budget_s:
            with lock:
                late += 1
            return
        try:
            spots, water = _spots(s, aoi)
        except (NoData, KeyError, OSError, ValueError, rasterio.errors.RasterioError):
            with lock:
                late += 1
            return
        if water < 0.02:
            return
        with lock:
            read.append(s)
            unchecked += max(len(spots) - PER_TILE, 0)
            waiting.extend(checks.submit(check, s, p) for p in spots[:PER_TILE])
        tell("scan", {"scene": s, "spots": spots[:PER_TILE]})

    with checks, ThreadPoolExecutor(4) as ex:
        list(ex.map(one, todo))
        for w in list(waiting):
            w.result()
    hits.sort(key=lambda h: -h.ship.length_m)
    return Sweep(aoi.name, hits, read, len(seen), len(seen - set(pics)), late, unchecked, round(time.time() - t0, 1))


__all__ = ["Hit", "Sweep", "area", "country_box", "pictures", "sweep"]
