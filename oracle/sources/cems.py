"""Copernicus EMS Rapid Mapping: free sub-metre optical COGs for disaster activations.

The Copernicus Emergency Management Service publishes, for every mapping activation
(EMSRxxx), the pre/post-event satellite images it used as Cloud Optimized GeoTIFFs
in a public S3 bucket. That includes commercial sub-metre optical imagery
(WorldView-3/Legion, Pléiades Neo, GeoEye-1, Pleiades, SkySat ...) over the affected
areas (typically a few km to a few tens of km per AOI). It is free to view and reuse
with attribution, and the catalog is exposed as a public REST API with no key.

There is no imagery for arbitrary places or dates: only where and when CEMS has
mapped a disaster. Coverage starts with the activations still listed by the API
(EMSR656 onward, 2024-present).
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from datetime import datetime, timedelta

import httpx

from ..config import CACHE_DIR
from ..geo import AOI, bbox_intersects
from ..http import client
from ..models import Render, Scene, parse_dt
from .base import SourceInfo

API = "https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api"
CACHE = CACHE_DIR / "cems"
LIST_TTL_S = 6 * 3600
DETAIL_TTL_S = 12 * 3600
PREFILTER_KM = 600  # centroid further than this from the AOI: skip without fetching products
MAX_DETAILS = 80  # most recent candidate activations fetched in one search

# Resolution classes that are worth a look next to Sentinel-2 (sub-2 m optical).
# HR+ (Sentinel-2, SPOT, radar) and the basemap mosaics are left out.
CLASS_GSD = {"VHR1": 0.5, "VHR2": 1.0, "Aerial": 0.2}
SENSOR_GSD = {
    "Pleiades Neo": 0.3,
    "Legion": 0.4,
    "WorldView-3": 0.4,
    "WorldView-2": 0.5,
    "GeoEye-1": 0.5,
    "Pleiades": 0.5,
    "SkySat": 0.5,
    "BlackSky": 0.5,
    "Satellogic": 0.8,
    "GeoSat-2": 0.8,
    "PeruSAT-1": 0.8,
    "Resurs-P": 1.0,
    "SPOT-6-7": 1.5,
}
SKIP_SENSORS = {"Sentinel-1", "Sentinel-2", "PlanetScope", "ESRI World Imagery", "Plane Imagery", ""}

_LOCK = threading.Lock()


# ---- API and small disk caches ---------------------------------------------------------------


def _get(c: httpx.Client, url: str, params: dict | None = None, attempts: int = 5):
    """GET JSON, waiting out the API's 429 throttle (it says how long) and retrying."""
    for i in range(attempts):
        r = c.get(url, params=params)
        if r.status_code == 429:
            m = re.search(r"(\d+)\s*seconds", r.text)
            time.sleep(min(int(m[1]) + 1 if m else 5 * (i + 1), 30))
            continue
        r.raise_for_status()
        return r.json()
    raise httpx.HTTPStatusError("CEMS API kept throttling", request=r.request, response=r)


def _activations(c: httpx.Client) -> list[dict]:
    """All public Rapid Mapping activations (id, centroid, activation time; no products)."""
    memo = CACHE / "activations.json"
    if memo.exists():
        try:
            d = json.loads(memo.read_text(encoding="utf-8"))
            if time.time() - d.get("at", 0) < LIST_TTL_S:
                return d["results"]
        except (OSError, ValueError):
            pass
    with _LOCK:
        if memo.exists():  # another thread may have refreshed while we waited
            try:
                d = json.loads(memo.read_text(encoding="utf-8"))
                if time.time() - d.get("at", 0) < LIST_TTL_S:
                    return d["results"]
            except (OSError, ValueError):
                pass
        out: list[dict] = []
        url: str | None = f"{API}/public-activations-info/"
        params: dict | None = {"limit": 100}
        while url:
            page = _get(c, url, params)
            out += page.get("results") or []
            url, params = page.get("next"), None
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = memo.with_suffix(".tmp")
        tmp.write_text(json.dumps({"at": time.time(), "results": out}), encoding="utf-8")
        tmp.replace(memo)
        return out


def _detail(c: httpx.Client, code: str) -> dict | None:
    """One activation with its AOIs and products, cached on disk."""
    p = CACHE / "details" / f"{code}.json"
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if time.time() - d.get("at", 0) < DETAIL_TTL_S and d.get("result"):
                return d["result"]
        except (OSError, ValueError):
            pass
    page = _get(c, f"{API}/public-activations/", {"code": code})
    results = page.get("results") or []
    act = results[0] if results else None
    if act:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"at": time.time(), "result": act}), encoding="utf-8")
        tmp.replace(p)
    return act


# ---- parsing helpers -------------------------------------------------------------------------


def _centroid(wkt: str | None) -> tuple[float, float] | None:
    """``POINT (lon lat)`` -> (lon, lat)."""
    m = re.search(r"\(\s*([-0-9.eE]+)\s+([-0-9.eE]+)\s*\)", wkt or "")
    return (float(m[1]), float(m[2])) if m else None


def _polygon(wkt: str | None) -> tuple[tuple[float, float, float, float], dict] | None:
    """First ring of a WKT POLYGON / MULTIPOLYGON -> (bbox, GeoJSON geometry)."""
    m = re.search(r"\(\s*\(([^()]+)\)", wkt or "")
    if not m:
        return None
    ring: list[tuple[float, float]] = []
    for pair in m[1].split(","):
        nums = pair.split()
        if len(nums) >= 2:
            try:
                ring.append((float(nums[0]), float(nums[1])))
            except ValueError:
                return None
    if len(ring) < 3:
        return None
    xs, ys = [x for x, _ in ring], [y for _, y in ring]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    return (min(xs), min(ys), max(xs), max(ys)), {"type": "Polygon", "coordinates": [[list(pt) for pt in ring]]}


def _km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    a = math.sin(math.radians(lat2 - lat1) / 2) ** 2
    a += math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 12742 * math.asin(min(1.0, math.sqrt(a)))


def _when(im: dict, product: dict, act: dict) -> datetime | None:
    """Acquisition time, falling back to product delivery / activation time."""
    v = product.get("version")
    for raw in (im.get("acquisitionTime"), v.get("deliveryTime") if isinstance(v, dict) else None, act.get("activationTime")):
        if raw:
            try:
                return parse_dt(raw)
            except ValueError:
                continue
    return None


def _cog_for(product: dict, image: dict) -> str | None:
    """The product's COG layer that belongs to this image (by file name)."""
    stem = (image.get("fileName") or "").rsplit("/", 1)[-1]
    stem = stem[:-4] if stem.lower().endswith(".tif") else stem
    if not stem:
        return None
    for layer in product.get("layers") or []:
        if layer.get("format") != "cog" or not layer.get("name"):
            continue
        base = layer["name"].rsplit("/", 1)[-1]
        if base in (f"{stem}_cog.tif", f"{stem}.tif", stem, f"{stem}_cog"):
            return layer["name"].lstrip("/")
    return None


# ---- source ----------------------------------------------------------------------------------


class CEMS:
    info = SourceInfo(
        key="cems",
        name="Copernicus EMS Rapid Mapping (free sub-metre optical, activation areas)",
        sensor="optical",
        resolution="0.3-1.5 m optical (WorldView, Pleiades Neo, Legion, GeoEye, SkySat ...)",
        coverage="worldwide disaster/crisis activation areas (EMSR, ~270 activations, 2024-present)",
        revisit="one-off pre/post-event collects per activation",
        license="Copernicus EMS / European Commission reuse notice (view with attribution)",
        best_gsd=0.4,
    )

    def search(self, aoi: AOI, start: datetime, end: datetime, *, max_cloud: float | None = None, limit: int = 50) -> list[Scene]:
        lat, lon = aoi.center
        out: list[Scene] = []
        with client() as c:
            acts = _activations(c)
            cands = []
            for a in acts:
                raw_t = a.get("activationTime")
                if not raw_t:
                    continue
                t = parse_dt(raw_t)
                # pre-event images can predate the activation by weeks
                if t < start - timedelta(days=90) or t > end + timedelta(days=1):
                    continue
                cen = _centroid(a.get("centroid"))
                if not cen or _km(lat, lon, cen[1], cen[0]) > PREFILTER_KM:
                    continue
                cands.append(a)
            cands.sort(key=lambda a: a["activationTime"], reverse=True)
            for a in cands[:MAX_DETAILS]:
                code = a["code"]
                try:
                    act = _detail(c, code)
                except (httpx.HTTPError, ValueError, KeyError):
                    continue
                if not act:
                    continue
                bucket = (act.get("aws_bucket") or "").rstrip("/")
                for aoi_d in act.get("aois") or []:
                    for product in aoi_d.get("products") or []:
                        extent = product.get("extent") or aoi_d.get("extent")
                        poly = _polygon(extent)
                        if not poly or not bucket:
                            continue
                        bbox, geom = poly
                        if not bbox_intersects(bbox, aoi.bbox):
                            continue
                        for k, im in enumerate(product.get("images") or []):
                            sensor = im.get("sensorName") or ""
                            cls = im.get("resolutionClass")
                            if cls not in CLASS_GSD or sensor in SKIP_SENSORS:
                                continue
                            t = _when(im, product, act)
                            if not t or not (start <= t <= end):
                                continue
                            layer = _cog_for(product, im)
                            if not layer:
                                continue
                            href = f"{bucket}/{layer}"
                            fallback = f"{code}-{aoi_d.get('number')}-{product.get('type')}-{k}"
                            stem = (im.get("fileName") or fallback).rsplit("/", 1)[-1]
                            stem = stem[:-4] if stem.lower().endswith(".tif") else stem
                            out.append(
                                Scene(
                                    id=f"cems-{stem}",
                                    source="cems",
                                    platform=sensor,
                                    sensor="optical",
                                    datetime=t,
                                    gsd=float(SENSOR_GSD.get(sensor, CLASS_GSD[cls])),
                                    bbox=bbox,
                                    geometry=geom,
                                    cloud_cover=None,
                                    item_url=f"https://mapping.emergency.copernicus.eu/activations/{code}",
                                    license="Copernicus EMS / European Commission reuse notice",
                                    attribution="Copernicus Emergency Management Service",
                                    render=Render(kind="rgb8", hrefs=[href], bands=[1, 2, 3]),
                                    extra={
                                        "event": f"{code} · {act.get('name') or ''}".strip(" ·"),
                                        "product": product.get("type"),
                                        "aoi": aoi_d.get("name"),
                                        "resolution_class": cls,
                                        "view_only": False,
                                    },
                                )
                            )
        # newest first, and do not let one activation fill the whole result
        out.sort(key=lambda s: s.datetime, reverse=True)
        return out[:limit]
