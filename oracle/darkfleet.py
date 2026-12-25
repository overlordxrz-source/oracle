"""Dark fleet hunter: ships radar can see that aren't broadcasting, and broadcasts with no ship.

Radar sees hulls at night and through cloud whether they want to be seen or not. AIS is what
ships say about themselves. Lay one over the other:

  broadcasting   a hull with its AIS position on top of it
  dark           a hull nobody claims, where receivers clearly hear other ships
  ghost          a big ship that says it is here, on open water, where radar sees nothing

The catch that ruins naive matching: a radar places a moving ship wrongly. Motion toward or
away from the satellite shifts the image along the orbit by (range / satellite speed) x radial
speed, up to ~800 m for a fast ship. So each AIS position is first moved to where the radar
would have drawn it, then matched one to one, by distance and length.

What is always there (platforms, wind turbines, buoys, rocks) is recognised from earlier
passes and dropped. Dark is a lead, never a verdict: receivers miss ships, small craft
needn't carry AIS, and navies may switch it off lawfully.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta

import httpx
import numpy as np
import rasterio
from scipy.optimize import linear_sum_assignment

from .geo import AOI
from .imagery import NoData
from .models import Scene

SAT_SPEED = 7590.0  # Sentinel-1, m/s
SAT_ALT = 693_000.0
MIN_DARK_M = 50.0  # smaller hulls often carry no AIS, lawfully, and 10 m radar measures them badly
GHOST_M = 120.0  # a ship this long can't hide from Sentinel-1 on open water
HEARD_KM = 25.0  # receivers count as working where they hear someone this close
MIN_HEARD = 3
MIN_CROSS_DB = 10.0


@dataclass
class Ship:
    """One vessel's AIS around the moment of the image."""

    mmsi: str
    lat: float
    lon: float
    sog: float | None  # knots
    cog: float | None
    length_m: float | None = None
    name: str = ""
    kind: str = ""
    err_m: float = 100.0
    lat_sar: float = 0.0  # where the radar should have drawn it
    lon_sar: float = 0.0


@dataclass
class Hull:
    lat: float
    lon: float
    length_m: float
    width_m: float
    axis_deg: float
    contrast: float
    status: str = "unknown"  # broadcasting | dark | fixed | small | echo | unknown (nobody heard here)
    ship: Ship | None = None
    offset_m: float | None = None
    nearest_m: float | None = None
    seen_before: int = 0
    cross_db: float | None = None  # cross-polarised echo above the sea


@dataclass
class Hunt:
    aoi: AOI
    scene_id: str
    time: datetime
    hulls: list[Hull]
    ghosts: list[Ship]
    heard: int  # ships broadcasting inside the area
    source: str  # where the AIS came from
    notes: list[str] = field(default_factory=list)

    def of(self, status: str) -> list[Hull]:
        return [h for h in self.hulls if h.status == status]

    @property
    def dark(self) -> list[Hull]:
        return self.of("dark")

    def sentence(self) -> str:
        n = len([h for h in self.hulls if h.status not in ("fixed", "echo")])
        t = f"Radar, {self.time:%d %b %H:%M} UTC: {n} hulls"
        if not self.heard:
            return f"{t}. No AIS was recorded here at that moment, so none of them can be called dark."
        d, g = self.dark, self.ghosts
        out = f"{t}, {len(self.of('broadcasting'))} matched to a broadcast"
        out += f", {len(d)} of {MIN_DARK_M:.0f} m or more with none" + (f" (longest {max(h.length_m for h in d):.0f} m)" if d else "")
        if g:
            out += f". {len(g)} large ship{'s' * (len(g) > 1)} claimed a position where radar sees nothing"
        return out + ". A lead, not proof: receivers miss ships, and navies may switch AIS off."

    def to_dict(self) -> dict:
        return {
            "bbox": [round(v, 4) for v in self.aoi.bbox],
            "name": self.aoi.name,
            "scene": self.scene_id,
            "time": self.time.isoformat(timespec="minutes"),
            "heard": self.heard,
            "ais": self.source,
            "text": self.sentence(),
            "notes": self.notes,
            "hulls": [_round(asdict(h)) for h in self.hulls],
            "ghosts": [_round(asdict(g)) for g in self.ghosts],
            "counts": {s: len(self.of(s)) for s in ("broadcasting", "dark", "small", "fixed", "echo", "unknown")},
        }


def _round(d: dict) -> dict:
    return {k: _round(v) if isinstance(v, dict) else round(v, 5) if isinstance(v, float) else v for k, v in d.items()}


# --------------------------------------------------------------------------- where radar draws a moving ship


def displaced(lat: float, lon: float, sog_kn: float, cog: float, ascending: bool, incidence: float = 38.0) -> tuple[float, float]:
    """Where a side-looking radar puts a ship moving at ``sog_kn`` toward ``cog``."""
    inc = math.radians(incidence)
    slant = SAT_ALT / math.cos(inc) * 1.03  # a little more on a round Earth
    # Ground track heading of a 98.2 degree orbit at this latitude; Sentinel-1 looks right.
    s = min(1.0, math.cos(math.radians(98.18)) / max(math.cos(math.radians(lat)), 0.15) * -1)
    up = -math.degrees(math.asin(s))  # north-going: a little west of north
    head = up if ascending else 180.0 - up
    look = head + 90.0
    v = (sog_kn or 0.0) * 0.514444
    away = v * math.cos(math.radians(cog - look)) * math.sin(inc)
    shift = -slant / SAT_SPEED * away  # moving away from the radar: drawn too early along the track
    n, e = shift * math.cos(math.radians(head)), shift * math.sin(math.radians(head))
    return lat + n / 110_574, lon + e / (111_320 * math.cos(math.radians(lat)))


def at_moment(rows: list[dict], when: datetime, ascending: bool) -> list[Ship]:
    """AIS rows {mmsi, t, lat, lon, sog, cog, length_m, name, kind} -> each ship at the instant of the image."""
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[str(r["mmsi"])].append(r)
    out = []
    for m, pts in by.items():
        pts.sort(key=lambda p: p["t"])
        b = [p for p in pts if p["t"] <= when]
        a = [p for p in pts if p["t"] > when]
        near = min(pts, key=lambda p: abs((p["t"] - when).total_seconds()))
        gap = abs((near["t"] - when).total_seconds())
        if gap > 900:
            continue
        sog, cog = near.get("sog"), near.get("cog")
        if b and a:
            p, q = b[-1], a[0]
            span = (q["t"] - p["t"]).total_seconds() or 1.0
            f = (when - p["t"]).total_seconds() / span
            lat, lon = p["lat"] + f * (q["lat"] - p["lat"]), p["lon"] + f * (q["lon"] - p["lon"])
            err = 40 + 0.6 * gap
        else:
            lat, lon, dt = near["lat"], near["lon"], (when - near["t"]).total_seconds()
            if sog and cog is not None and sog < 60:
                d = sog * 0.514444 * dt
                lat += d * math.cos(math.radians(cog)) / 110_574
                lon += d * math.sin(math.radians(cog)) / (111_320 * math.cos(math.radians(lat)))
            err = 60 + 1.5 * abs(dt)
        pick = lambda k, pts=pts: next((p[k] for p in pts if p.get(k)), None)  # noqa: E731
        s = Ship(m, lat, lon, sog, cog, pick("length_m"), pick("name") or "", str(pick("kind") or ""), err)
        s.lat_sar, s.lon_sar = displaced(lat, lon, sog, cog, ascending) if sog and cog is not None and sog < 60 else (lat, lon)
        out.append(s)
    return out


# --------------------------------------------------------------------------- matching


def _xy(lat: np.ndarray, lon: np.ndarray, lat0: float) -> np.ndarray:
    return np.stack([np.asarray(lon) * 111_320 * math.cos(math.radians(lat0)), np.asarray(lat) * 110_574], -1)


def match(hulls: list[Hull], ships: list[Ship], aoi: AOI) -> list[Ship]:
    """Label every hull; returns the ships no hull was found for."""
    if not hulls:
        return list(ships)
    lat0 = aoi.center[0]
    H = _xy([h.lat for h in hulls], [h.lon for h in hulls], lat0)
    free = set(range(len(ships)))
    if ships:
        S = _xy([s.lat_sar for s in ships], [s.lon_sar for s in ships], lat0)
        S0 = _xy([s.lat for s in ships], [s.lon for s in ships], lat0)
        d = np.linalg.norm(H[:, None] - S[None], axis=-1)
        raw = np.linalg.norm(H[:, None] - S0[None], axis=-1)
        cost = np.full(d.shape, 1e6)
        for i, h in enumerate(hulls):
            for j, s in enumerate(ships):
                # Course wobble and turning make the shift itself uncertain.
                sig = math.hypot(s.err_m, 60 + 0.25 * math.dist(S[j], S0[j]) + 0.25 * (s.length_m or 100))
                z = d[i, j] / sig
                if z > 4 or d[i, j] > 1500:
                    continue
                c = 0.5 * z * z
                if s.length_m:  # radar smears hulls, so only a gross mismatch counts
                    c += 0.5 * min(((h.length_m - s.length_m) / max(45.0, 0.45 * s.length_m)) ** 2, 9)
                cost[i, j] = c
        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci, strict=True):
            if cost[i, j] < 10:
                hulls[i].status, hulls[i].ship, hulls[i].offset_m = "broadcasting", ships[j], float(d[i, j])
                free.discard(j)
        heard = (raw < HEARD_KM * 1000).sum(1)
        near = np.minimum(d, raw).min(1)
    else:
        heard, near = np.zeros(len(hulls)), np.full(len(hulls), np.nan)
    known = [(H[i], h) for i, h in enumerate(hulls) if h.status == "broadcasting"]
    for i, h in enumerate(hulls):
        h.nearest_m = None if np.isnan(near[i]) else float(near[i])
        if h.status == "broadcasting":
            continue
        if any(np.linalg.norm(H[i] - xy) < 120 + 0.75 * max(k.length_m, k.ship.length_m or 0) for xy, k in known):
            h.status = "echo"  # a second blob of a ship already named: its wake or a sidelobe
        elif heard[i] < MIN_HEARD:
            h.status = "unknown"
        elif h.length_m < MIN_DARK_M:
            h.status = "small"
        else:
            h.status = "dark"
    return [ships[j] for j in sorted(free)]


# --------------------------------------------------------------------------- the hunt


def _chips(scene: Scene, href: str, hulls: list[Hull]) -> list[np.ndarray]:
    """A 1 km chip in dB around each hull, all cut from one read (the hulls are neighbours)."""
    from pyproj import Transformer

    from .imagery import Grid, read_href, resolve_href, to_db

    lats, lons = [h.lat for h in hulls], [h.lon for h in hulls]
    dy = 0.6 / 110.574
    dx = dy / math.cos(math.radians(lats[0]))
    g = Grid.for_aoi(AOI((min(lons) - dx, min(lats) - dy, max(lons) + dx, max(lats) + dy)), 10.0)
    db = to_db(read_href(resolve_href(href, scene.render), g, [1])[0], scene.render.power)
    tr = Transformer.from_crs(4326, g.crs, always_xy=True)
    out = []
    for la, lo in zip(lats, lons, strict=True):
        c, r = (int(v) for v in ~g.transform @ tr.transform(lo, la))
        out.append(np.pad(db, 50, constant_values=np.nan)[r : r + 101, c : c + 101])
    return out


def _peak(db: np.ndarray, reach: int) -> float:
    """How far the brightest pixel within ``reach`` of the centre stands above the surroundings, dB."""
    r, c = db.shape[0] // 2, db.shape[1] // 2
    near = db[r - reach : r + reach + 1, c - reach : c + reach + 1]
    return float(np.nanmax(near) - np.nanmedian(db)) if np.isfinite(near).any() else float("nan")


def second_look(scene: Scene, aoi: AOI, hulls: list[Hull], n: int = 4) -> None:
    """Two checks on small chips, before anything is called dark.

    Cross-polarised echo: only big steel structures return one; waves and small craft don't.
    Earlier passes on the same orbit: platforms, turbines and rocks are there every time, and
    so are the ghost echoes that bridges throw across the water. A ship under way isn't.
    """
    from concurrent.futures import ThreadPoolExecutor

    from .search import search

    past = search(aoi, scene.datetime - timedelta(days=100), scene.datetime - timedelta(days=3), sources=[scene.source], limit=100, sort="date",
                  min_coverage=0.4).scenes  # fmt: skip
    same = [s for s in past if s.extra.get("relative_orbit") == scene.extra.get("relative_orbit")]
    past = (same if len(same) >= 3 else past)[:n]
    cross = scene.extra.get("cross_pol")

    groups: dict[tuple[int, int], list[Hull]] = defaultdict(list)
    for h in hulls:  # about 4 km squares
        groups[(int(h.lat / 0.036), int(h.lon * math.cos(math.radians(aoi.center[0])) / 0.036))].append(h)

    def run(job: tuple[list[Hull], Scene | None]) -> list[float]:
        hs, s = job
        href, reach = (cross, 3) if s is None else (s.render.hrefs[0], 6)
        try:
            return [_peak(c, reach) for c in _chips(s or scene, href, hs)] if href else [float("nan")] * len(hs)
        except (rasterio.errors.RasterioError, httpx.HTTPError, NoData):  # outside that pass, or unreadable
            return [float("nan")] * len(hs)

    with ThreadPoolExecutor(16) as pool:
        jobs = [(g, s) for s in (None, *past) for g in groups.values()]
        for (g, s), dbs in zip(jobs, pool.map(run, jobs), strict=True):
            for h, db in zip(g, dbs, strict=True):
                if s is None:
                    h.cross_db = None if math.isnan(db) else db
                else:
                    h.seen_before += db > 11


def _coverage(scene: Scene, aoi: AOI):
    """What the image really covers, where it is open sea, and a function lon, lat -> (row, col)."""
    from pyproj import Transformer
    from scipy import ndimage

    from .imagery import Grid, read_render
    from .landmask import water_mask

    grid = Grid.for_aoi(aoi, 100.0)
    raw = read_render(scene.render, grid)[0]
    imaged = np.isfinite(raw) & (raw > 0)
    water = water_mask(grid)
    core = None if water is None else ndimage.binary_erosion(water & imaged, iterations=8)  # 800 m from shore and image edge
    tr = Transformer.from_crs(4326, grid.crs, always_xy=True)

    def where(lon: float, lat: float) -> tuple[int, int]:
        c, r = ~grid.transform @ tr.transform(lon, lat)
        return math.floor(r), math.floor(c)

    return imaged, core, where


def _at(mask: np.ndarray, rc: tuple[int, int], edge: bool = False) -> bool:
    """Is that spot in the mask? ``edge`` also accepts a spot up to 500 m outside it."""
    r, c = rc
    if not edge:
        return 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1] and bool(mask[r, c])
    return bool(mask[max(r - 5, 0) : max(r + 6, 0), max(c - 5, 0) : max(c + 6, 0)].any())


def hunt(aoi: AOI, scene: Scene, rows: list[dict], source: str, check_fixed: bool = True) -> Hunt:
    from .detect import detect_ships

    found = detect_ships(scene, aoi)
    hulls = [Hull(d.lat, d.lon, d.length_m, d.width_m, d.heading_deg, d.contrast) for d in found.detections]
    ships = at_moment(rows, scene.datetime, scene.extra.get("orbit_state") == "ascending")
    imaged, open_sea, where = _coverage(scene, aoi)
    # Only ships radar had a chance to see can be missing from the picture.
    ships = [x for x in ships if _at(imaged, where(x.lon_sar, x.lat_sar), edge=True)]
    lost = match(hulls, ships, aoi)
    if check_fixed:
        suspects = sorted((h for h in hulls if h.status in ("dark", "unknown")), key=lambda h: -h.length_m)[:250]
        second_look(scene, aoi, suspects)
        for h in suspects:
            if h.seen_before >= 2:
                h.status = "fixed"
            elif h.cross_db is not None and h.cross_db < MIN_CROSS_DB:
                h.status = "small"
        # Among turbines or platforms, one more echo is one more turbine.
        built = [h for h in hulls if h.status == "fixed"]
        if len(built) >= 4:
            F = _xy([h.lat for h in built], [h.lon for h in built], aoi.center[0])
            for h in hulls:
                if h.status in ("dark", "unknown"):
                    d = np.linalg.norm(F - _xy([h.lat], [h.lon], aoi.center[0]), axis=1)
                    if (d < 2500).sum() >= 4:
                        h.status = "fixed"
    inside = [x for x in ships if _at(imaged, where(x.lon_sar, x.lat_sar))]
    ghosts = []
    if open_sea is not None and hulls:
        H = _xy([h.lat for h in hulls], [h.lon for h in hulls], aoi.center[0])
        for x in lost:
            if (x.length_m or 0) < GHOST_M or x.err_m > 250 or not _at(open_sea, where(x.lon_sar, x.lat_sar)):
                continue
            if np.linalg.norm(H - _xy([x.lat_sar], [x.lon_sar], aoi.center[0]), axis=1).min() > 700:
                ghosts.append(x)
    return Hunt(aoi, scene.id, scene.datetime, hulls, ghosts, len(inside), source, list(found.warnings))


def follow(hunts: list[Hunt], min_p: float = 0.3) -> list[dict]:
    """The same dark hull in the next pass? Uses Oracle's object tracker, so each link has a probability."""
    from .observations import VESSEL, Observation
    from .tracking import Track, associate

    tracks: list[Track] = []
    for h in sorted(hunts, key=lambda h: h.time):
        w, hh = h.aoi.size_km()
        batch = [Observation(VESSEL, x.lat, x.lon, h.time, h.scene_id, "sentinel-1", "darkfleet", length_m=x.length_m, width_m=x.width_m,
                             axis_deg=x.axis_deg, attrs={"gsd": 10.0}) for x in h.dark]  # fmt: skip
        chosen, _ = associate(tracks, batch, w * hh * 1e6)
        for j, o in enumerate(batch):
            i, p = chosen.get(j, (None, 1.0))
            if i is not None and p >= min_p:
                tracks[i].obs.append(o)
                tracks[i].probs.append(p)
            else:
                tracks.append(Track(o.id, "vessel", [o], [1.0]))
    return [
        {"id": t.id, "n": len(t.obs), "p": round(math.prod(t.probs[1:]), 2), "length_m": round(float(np.median([o.length_m for o in t.obs]))),
         "path": [[round(o.lon, 5), round(o.lat, 5), o.time.isoformat(timespec="minutes")] for o in t.obs]}
        for t in sorted(tracks, key=lambda t: -len(t.obs)) if len(t.obs) > 1
    ]  # fmt: skip


def newest_pass(aoi: AOI, days: float = 14, before: datetime | None = None) -> Scene:
    from datetime import timezone

    from .search import search

    end = before or datetime.now(timezone.utc)
    got = search(aoi, end - timedelta(days=days), end, sources=["sentinel-1"], limit=30, sort="date", min_coverage=0.5).scenes
    if not got:
        raise NoData(f"no Sentinel-1 pass over this water in the last {days:.0f} days")
    return got[0]
