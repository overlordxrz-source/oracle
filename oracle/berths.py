"""Berth watch: which ships are tied up in a harbour, and when did the big one leave?

Ship detectors need open water around a hull, so they are blind exactly where navies keep
their ships: alongside a pier. Berth watch needs no detector and no training. It learns the
harbour from its own history:

  1. Read every clear Sentinel-2 image of the harbour over ~a year (tiny windows, seconds).
  2. A pixel that is water on *some* dates is somewhere a ship could float. Land, piers and
     cranes are never water, so they drop out by themselves, to the pixel.
  3. On each date, whatever covers "sometimes water" is a ship. Measure it: length, width
     and deck area (sub-pixel, from how far each edge pixel is from pure water).
  4. Hulls at the same spot on different dates make a berth timeline: arrived, left.

What 10 m pixels support: size, and therefore class at a naval base. An aircraft carrier's
flight deck (~330 x 77 m, ~1.8 ha) is unlike anything else moored at one; big amphibious
ships (~250 m), destroyers (~155 m) and smaller hulls separate cleanly by length. They do
not support a name. Names come from reporting (``live.fleet``) and are kept apart from what
the image shows. A loaded tanker or container ship can match a carrier's length, so away
from naval bases the label is only ever "300 m+ hull".
"""

from __future__ import annotations

import hashlib
import io
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.enums import Resampling
from scipy import ndimage

from .config import CACHE_DIR
from .geo import AOI
from .http import log
from .imagery import Grid, NoData
from .models import Scene

WINDOW_DIR = CACHE_DIR / "berths"
MIN_LENGTH_M = 90.0


@dataclass(frozen=True)
class Harbor:
    name: str
    lat: float
    lon: float
    radius_km: float
    country: str
    carriers: str = ""  # which carriers are based or built here (public knowledge)


HARBORS: dict[str, Harbor] = {
    h.name: h
    for h in (
        Harbor("Naval Station Norfolk", 36.9535, -76.3290, 1.35, "United States", "Atlantic Fleet carriers"),
        Harbor("Newport News Shipbuilding", 36.9890, -76.4430, 1.1, "United States", "carriers under construction and overhaul"),
        Harbor("Naval Air Station North Island", 32.7100, -117.1880, 1.2, "United States", "Pacific Fleet carriers"),
        Harbor("Naval Base Kitsap-Bremerton", 47.5575, -122.6420, 1.2, "United States", "Pacific Fleet carriers and overhaul"),
        Harbor("Naval Station Mayport", 30.3950, -81.4080, 1.2, "United States"),
        Harbor("Pearl Harbor", 21.3560, -157.9600, 1.8, "United States"),
        Harbor("Yokosuka", 35.2915, 139.6655, 0.9, "Japan", "USS George Washington"),
        Harbor("Sasebo", 33.1580, 129.7130, 1.3, "Japan", "US amphibious ships"),
        Harbor("Naval Station Rota", 36.6190, -6.3250, 1.2, "Spain"),
        Harbor("Toulon", 43.1090, 5.9180, 1.6, "France", "Charles de Gaulle"),
        Harbor("Portsmouth", 50.8060, -1.1080, 1.3, "United Kingdom", "Queen Elizabeth class"),
        Harbor("Taranto", 40.4350, 17.2350, 2.2, "Italy", "Cavour"),
        Harbor("Karwar", 14.7680, 74.1300, 1.8, "India", "Vikramaditya, Vikrant"),
        Harbor("Dalian shipyard", 38.9330, 121.6130, 1.4, "China", "carrier construction and refit"),
        Harbor("Yulin", 18.2110, 109.6900, 2.2, "China", "Shandong"),
        Harbor("Severomorsk", 69.0780, 33.4200, 1.8, "Russia"),
        Harbor("Sevastopol", 44.6200, 33.5450, 2.2, "Crimea"),
        Harbor("Novorossiysk", 44.7200, 37.8050, 2.4, "Russia"),
        Harbor("Tartus", 34.9080, 35.8650, 1.4, "Syria"),
        Harbor("Bandar Abbas naval base", 27.1430, 56.2080, 1.8, "Iran"),
        Harbor("Busan", 35.1030, 129.1020, 1.6, "South Korea", "visiting US carriers"),
        Harbor("Changi Naval Base", 1.3180, 104.0270, 1.6, "Singapore", "visiting carriers"),
        Harbor("Mina Jebel Ali", 25.0110, 55.0510, 2.4, "United Arab Emirates", "visiting US carriers"),
    )
}


def find_harbor(text: str) -> Harbor | None:
    t = text.lower()
    best = None
    for h in HARBORS.values():
        key = h.name.lower()
        words = [w for w in key.replace("-", " ").split() if len(w) > 4 and w not in ("naval", "station", "shipyard", "harbor")]
        if key in t or any(w in t for w in words):
            if best is None or len(key) > len(best.name):
                best = h
    return best


@dataclass
class Hull:
    lat: float
    lon: float
    length_m: float
    width_m: float
    area_m2: float
    axis_deg: float
    cls: str
    outline: list[list[float]]
    berth: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("length_m", "width_m", "area_m2", "axis_deg"):
            d[k] = round(d[k])
        d["lat"], d["lon"] = round(self.lat, 6), round(self.lon, 6)
        return d


@dataclass
class Look:
    """One clear image of the harbour."""

    scene: Scene
    clear: float
    hulls: list[Hull] = field(default_factory=list)
    rgb: np.ndarray | None = None

    @property
    def time(self) -> datetime:
        return self.scene.datetime


@dataclass
class Census:
    harbor: Harbor
    grid: Grid
    looks: list[Look]  # oldest first
    notes: list[str] = field(default_factory=list)

    @property
    def id(self) -> str:
        return hashlib.sha1(f"{self.harbor.name}|{','.join(k.scene.id for k in self.looks)}".encode()).hexdigest()[:12]

    @property
    def latest(self) -> Look | None:
        return self.looks[-1] if self.looks else None

    def carriers(self, look: Look | None = None) -> list[Hull]:
        look = look or self.latest
        return [h for h in look.hulls if h.cls == "carrier-size"] if look else []

    def timeline(self) -> list[dict]:
        """Per berth: visits with the date bracket in which each hull arrived and left."""
        by: dict[str, dict[int, Hull]] = {}
        for i, k in enumerate(self.looks):
            for h in k.hulls:
                cur = by.setdefault(h.berth, {})
                if i not in cur or h.area_m2 > cur[i].area_m2:
                    cur[i] = h
        out = []
        day = lambda i: self.looks[i].scene.date  # noqa: E731
        for berth, seen in by.items():
            idx = sorted(seen)
            run = [idx[0]]
            runs = []
            for a, b in zip(idx, idx[1:], strict=False):
                same = (
                    b == a + 1
                    and (seen[a].cls == seen[b].cls or min(seen[a].length_m, seen[b].length_m) >= 285)
                    and abs(seen[a].length_m - seen[b].length_m) < 0.15 * seen[a].length_m
                )
                if same:
                    run.append(b)
                else:
                    runs.append(run)
                    run = [b]
            runs.append(run)
            for r in runs:
                hs = [seen[i] for i in r]
                m = hs[len(hs) // 2]
                out.append(
                    {
                        "berth": berth,
                        "lat": round(m.lat, 6),
                        "lon": round(m.lon, 6),
                        "cls": max({h.cls for h in hs}, key=[h.cls for h in hs].count),
                        "length_m": round(float(np.median([h.length_m for h in hs]))),
                        "first_seen": day(r[0]),
                        "last_seen": day(r[-1]),
                        "looks": len(r),
                        "arrived_after": day(r[0] - 1) if r[0] > 0 else None,
                        "left_before": day(r[-1] + 1) if r[-1] + 1 < len(self.looks) else None,
                    }
                )
        return sorted(out, key=lambda v: (v["last_seen"], v["length_m"]), reverse=True)

    def image(self, look: Look | None = None, scale: int = 5, boxes: bool = True) -> Image.Image:
        look = look or self.latest
        if look is None or look.rgb is None:
            raise NoData("no image")
        img = Image.fromarray(look.rgb).resize((look.rgb.shape[1] * scale, look.rgb.shape[0] * scale), Image.BICUBIC)
        if boxes:
            d = ImageDraw.Draw(img)
            tr = Transformer.from_crs(4326, self.grid.crs, always_xy=True)
            inv = ~self.grid.transform
            for h in look.hulls:
                pts = [inv @ tr.transform(x, y) for x, y in h.outline]
                pts = [(x * scale, y * scale) for x, y in pts]
                col = (255, 255, 255) if h.cls == "carrier-size" else (120, 170, 235)
                if len(pts) > 2:
                    d.polygon(pts, outline=col, width=2)
                if h.cls == "carrier-size":
                    d.text((max(p[0] for p in pts) + 4, min(p[1] for p in pts)), f"{h.length_m:.0f} m", fill=col)
        return img

    def png(self, date: str | None = None, boxes: bool = True) -> bytes:
        look = next((k for k in self.looks if k.scene.date == date), None) if date else self.latest
        buf = io.BytesIO()
        self.image(look, boxes=boxes).save(buf, format="PNG")
        return buf.getvalue()

    def to_dict(self) -> dict:
        k = self.latest
        return {
            "id": self.id,
            "harbor": asdict(self.harbor),
            "looks": [
                {
                    "date": x.scene.date,
                    "scene_id": x.scene.id,
                    "clear": round(x.clear, 2),
                    "carriers": len(self.carriers(x)),
                    "hulls": len(x.hulls),
                }
                for x in self.looks
            ],
            "latest": {"date": k.scene.date, "time": k.time.isoformat(), "hulls": [h.to_dict() for h in k.hulls]} if k else None,
            "timeline": self.timeline(),
            "notes": self.notes,
        }


# --------------------------------------------------------------------------- reading


def _window(scene: Scene, grid: Grid) -> dict | None:
    """Green, red, blue, NIR + clear mask for one date, cached on disk (they never change)."""
    from .change import SCL_BAD, _read_band

    key = hashlib.sha1(f"{scene.id}|{grid.bounds}|{grid.width}|v2".encode()).hexdigest()[:20]
    path = WINDOW_DIR / f"{key}.npz"
    if path.exists():
        try:
            z = np.load(path)
            return {k: z[k] for k in z.files}
        except (OSError, ValueError, KeyError):
            path.unlink(missing_ok=True)
    scale = scene.extra.get("reflectance_scale", 0.0001)
    offset = scene.extra.get("reflectance_offset", 0.0)
    try:
        out = {b: (_read_band(scene, b, grid) * scale + offset).astype(np.float32) for b in ("green", "nir", "red", "blue")}
        out["scl"] = np.nan_to_num(_read_band(scene, "scl", grid, Resampling.nearest)).astype(np.uint8)
    except Exception as exc:  # noqa: BLE001 - one unreadable date must not sink the year
        log(f"  berth {scene.date}: {type(exc).__name__}")
        return None
    out["bad"] = np.isin(out["scl"], [c for c in SCL_BAD if c not in (1, 3)])  # dark hulls read as "shadow"
    WINDOW_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def _water_index(w: dict) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w["green"] - w["nir"]) / np.maximum(np.abs(w["green"]) + np.abs(w["nir"]), 1e-3)


def _classify(length: float, area: float, width: float) -> str:
    # Measured on ~60 looks at US carriers: 333-348 x 72-82 m, 18,500-20,700 m2.
    # Amphibious assault ships are 250-276 x 42 m, 8,000 m2. The flight deck's width is the
    # giveaway, which also catches the shorter French and British carriers (260-284 x 64-73 m).
    if 245 <= length <= 372 and 11_000 <= area <= 25_000 and 56 <= width <= 98:
        return "carrier-size"
    if 195 <= length < 285 and area >= 5_000:
        return "large amphibious / auxiliary"
    if length >= 285:
        return "300 m+ hull"
    if length >= 120:
        return "destroyer / frigate size"
    return "smaller hull"


def _measure(mask: np.ndarray, cover: np.ndarray, grid: Grid, tr: Transformer) -> Hull | None:
    rr, cc = np.nonzero(mask)
    w = cover[rr, cc]
    area = float(w.sum()) * grid.res**2
    xs, ys = grid.transform @ (cc + 0.5, rr + 0.5)
    pts = np.stack([np.asarray(xs), np.asarray(ys)], 1)
    mu = np.average(pts, axis=0, weights=w)
    cov = np.cov((pts - mu).T, aweights=np.maximum(w, 1e-3)) if len(pts) > 2 else np.eye(2)
    ev, vec = np.linalg.eigh(cov)
    u, v = vec[:, 1], vec[:, 0]
    pu, pv = (pts - mu) @ u, (pts - mu) @ v
    # Extent along each axis from the coverage profile: the outermost slice counts only by
    # how much of it is ship, which removes the ~2 pixel overshoot of a pixel-count length.
    length = _extent(pu, w, grid.res)
    if length < MIN_LENGTH_M:
        return None
    width = _extent(pv, w, grid.res)
    corners = [
        mu + a * u + b * v for a, b in ((pu.max(), pv.max()), (pu.max(), pv.min()), (pu.min(), pv.min()), (pu.min(), pv.max()))
    ]
    lon, lat = tr.transform(*mu)
    axis = (math.degrees(math.atan2(u[0], u[1])) + 180) % 180
    return Hull(lat, lon, length, width, area, axis, _classify(length, area, width), [list(tr.transform(*c)) for c in corners])


def _extent(p: np.ndarray, w: np.ndarray, res: float) -> float:
    lo = np.floor(p.min() / res) * res
    k = ((p - lo) / res).astype(int)
    prof = np.bincount(k, weights=w)
    full = np.percentile(prof[prof > 0], 60)
    edge = np.clip(prof / max(0.5 * full, 1e-6), 0, 1)
    solid = np.nonzero(edge >= 1)[0]
    if not len(solid):
        return float(edge.sum() * res)
    a, b = solid[0], solid[-1]
    return float((b - a + 1 + (edge[a - 1] if a else 0) + (edge[b + 1] if b + 1 < len(edge) else 0)) * res)


# --------------------------------------------------------------------------- census


def census(harbor: Harbor | str, months: float = 14, max_scenes: int = 70, end: datetime | None = None) -> Census:
    """Every clear look at a harbour over the period, with the ships alongside in each."""
    from .search import search

    if isinstance(harbor, str):
        h = HARBORS.get(harbor) or find_harbor(harbor)
        if h is None:
            raise ValueError(f"unknown harbour {harbor!r}; known: {', '.join(HARBORS)}")
        harbor = h
    end = end or datetime.now(timezone.utc)
    aoi = AOI.from_point(harbor.lat, harbor.lon, harbor.radius_km, harbor.name)
    found = search(
        aoi,
        end - timedelta(days=30.5 * months),
        end,
        sources=["sentinel-2"],
        max_cloud=45,
        limit=200,
        sort="date",
        min_coverage=0.97,
    ).scenes
    if len(found) > max_scenes:  # all of the last 90 days, thinned before that
        recent = [s for s in found if (end - s.datetime).days <= 90]
        older = [s for s in found if s not in recent]
        keep = max(max_scenes - len(recent), 10)
        older = [older[i] for i in np.unique(np.linspace(0, len(older) - 1, keep).astype(int))] if older else []
        found = recent + older
    if len(found) < 4:
        raise NoData(f"only {len(found)} usable images of {harbor.name}")
    grid = Grid.for_aoi(aoi, 10.0, max_pixels=700)
    with ThreadPoolExecutor(12) as pool:
        wins = list(pool.map(lambda s: _window(s, grid), found))
    data = [(s, w) for s, w in zip(found, wins, strict=True) if w is not None]
    data.sort(key=lambda t: t[0].datetime)
    try:
        from .landmask import water_mask

        prior = water_mask(grid)
    except Exception:  # noqa: BLE001 - the map only refines the harbour outline
        prior = None
    return analyse(harbor, grid, data, prior)


# Near-infrared is what separates ship from water: water absorbs it completely (0-1%
# reflectance, even inside a hull's shadow) while decks, piers and land return 4-30%.
WET_NIR = 0.02  # above the day's water level: still water
SHIP_NIR = 0.03


def analyse(harbor: Harbor, grid: Grid, data: list[tuple[Scene, dict]], land_prior: np.ndarray | None = None) -> Census:
    """The measurement itself, separated from downloading so it can be tested offline.

    ``land_prior``: True where a map says water; pixels far from any water never count.
    """
    use, nir, ok_all = [], [], []
    for s, w in data:
        ok = np.isfinite(w["nir"]) & ~w["bad"]
        if ok.mean() < 0.8:
            continue
        use.append((s, w, float(ok.mean())))
        nir.append(np.where(ok, w["nir"], np.nan))
        ok_all.append(ok & (_water_index(w) > 0.0))
    if len(use) < 4:
        raise NoData(f"only {len(use)} clear images of {harbor.name}")
    stack = np.stack(nir)
    with np.errstate(all="ignore"):
        always = np.nanpercentile(stack, 80, axis=0) < np.nanmin(np.nanpercentile(stack, 80, axis=0)) + 0.03
    if always.sum() < 50:
        raise NoData(f"no open water found around {harbor.name}")
    level = np.array([np.nanmedian(a[always]) for a in stack])
    spread = np.array([np.nanpercentile(a[always], 90) - np.nanmedian(a[always]) for a in stack])
    good = (level < 0.06) & (spread < 0.03)  # glint or haze: water doesn't look like water that day
    if good.sum() < 4:
        raise NoData(f"too few usable images of {harbor.name}")
    use = [u for u, g in zip(use, good, strict=True) if g]
    above = stack[good] - level[good][:, None, None]
    wetlike = (above < WET_NIR) & np.stack(ok_all)[good]
    n_ok = np.isfinite(above).sum(0)
    freq = wetlike.sum(0) / np.maximum(n_ok, 1)
    floats = (freq >= 0.1) & (wetlike.sum(0) >= 2)  # somewhere a ship could be
    # Tie it to the harbour: shaded roofs and hillsides also go dark in winter, but they
    # aren't joined to the sea.
    sea = always if land_prior is None else always | (land_prior & (freq > 0.03))
    near_sea = ndimage.binary_dilation(sea, iterations=4)
    lab, _ = ndimage.label(floats | sea)
    joined = np.isin(lab, [v for v in np.unique(lab[sea]) if v > 0])
    floats = floats & joined & near_sea
    tr = Transformer.from_crs(grid.crs, 4326, always_xy=True)
    looks: list[Look] = []
    for (s, w, frac), ab in zip(use, above, strict=True):
        ship = floats & (np.nan_to_num(ab) > SHIP_NIR)
        lab, _ = ndimage.label(ndimage.binary_opening(ship, structure=np.ones((2, 2))), structure=np.ones((3, 3)))
        rgb = np.clip(np.nan_to_num(np.stack([w["red"], w["green"], w["blue"]], -1)) / 0.22, 0, 1) ** 0.7
        look = Look(s, frac, rgb=(rgb * 255).astype(np.uint8))
        for i, sl in enumerate(ndimage.find_objects(lab), 1):
            if sl is None or min(sl[0].start, sl[1].start) == 0 or sl[0].stop == ship.shape[0] or sl[1].stop == ship.shape[1]:
                continue  # cut off by the edge of the window: can't be measured
            m = np.zeros_like(ship)
            m[sl] = lab[sl] == i
            if m.sum() < 12:
                continue
            # Edge pixels are part ship, part water: weigh each by its share of deck brightness.
            deck = float(np.percentile(ab[m], 60))
            ring = ndimage.binary_dilation(m) & floats
            cover = np.where(ring, np.clip(np.nan_to_num(ab) / max(deck, 0.04), 0, 1), 0)
            hull = _measure(ring & (cover > 0.12), cover, grid, tr)
            if hull is None:
                continue
            fill = hull.area_m2 / max(hull.length_m * hull.width_m, 1)
            if fill < 0.45 or hull.width_m > 0.62 * hull.length_m or hull.length_m > 420:
                continue  # rafts of small craft, booms, exposed mud: not one hull
            look.hulls.append(hull)
        looks.append(look)
    looks = _drop_murky(looks)
    _name_berths(looks)
    c = Census(harbor, grid, looks)
    c.notes.append(f"{len(looks)} clear images from {len(data)} read; ships >= {MIN_LENGTH_M:.0f} m")
    return c


def _drop_murky(looks: list[Look]) -> list[Look]:
    """Thin haze or glint smears neighbouring hulls together: ships suddenly 150 m wide.
    No ship is wider than ~80 m, so an image full of such hulls is a bad image, not a fleet."""
    out = []
    for k in looks:
        fat = sum(h.width_m > 95 and h.length_m > 200 for h in k.hulls)
        if fat >= 2 and fat > 0.2 * len(k.hulls):
            continue
        k.hulls = [h for h in k.hulls if h.width_m <= 110]
        out.append(k)
    return out


def _name_berths(looks: list[Look], tol_m: float = 75.0) -> None:
    """Give hulls at the same spot on different dates the same berth id (A, B, ...)."""
    from .gazetteer import distance_km

    centers: list[list[float]] = []  # lat, lon, n
    hulls = sorted((h for k in looks for h in k.hulls), key=lambda h: -h.area_m2)
    ids: dict[int, int] = {}
    for h in hulls:
        best, bd = None, tol_m
        for j, (la, lo, _) in enumerate(centers):
            d = distance_km(h.lat, h.lon, la, lo) * 1000
            if d < bd:
                best, bd = j, d
        if best is None:
            centers.append([h.lat, h.lon, 1])
            best = len(centers) - 1
        ids[id(h)] = best
    order = sorted(range(len(centers)), key=lambda j: -centers[j][0])  # north to south
    letter = {j: _letters(k) for k, j in enumerate(order)}
    for h in hulls:
        h.berth = letter[ids[id(h)]]


def _letters(k: int) -> str:
    s = ""
    k += 1
    while k:
        k, r = divmod(k - 1, 26)
        s = chr(65 + r) + s
    return s


_RECENT: dict[str, Census] = {}


def remember(c: Census, keep: int = 12) -> Census:
    _RECENT[c.id] = c
    while len(_RECENT) > keep:
        _RECENT.pop(next(iter(_RECENT)))
    return c


def recall(cid: str) -> Census | None:
    return _RECENT.get(cid)
