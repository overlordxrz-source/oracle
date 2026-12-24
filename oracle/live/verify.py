"""Did something really happen on the ground? A permutation test on satellite images.

Any two images of a town differ: sun, season, rain, harvest, haze. So "it changed" is no
evidence. Oracle asks a sharper question: *is the image after the event more different from
the past than the past ever was from itself?*

  1. Read up to six images from before the event and up to two from after it.
  2. Score the "after" image against the median of the past, per kind of effect:
       burn       vegetation or roofs gone to char (NBR drop, dark near-infrared)
       water      open water where none of the past images had any (MNDWI, or radar)
       disturbed  surface altered across most bands by many times its own past variation
  3. Now pretend each past image was the "after" one, with the others as its past. That gives
     what this exact place produces when nothing happened: the control areas.
  4. Seen only if the real area beats every control by a wide margin, it is compact rather
     than the whole scene, and it is still there in the next image when there is one.

With six controls, chance alone beats them all at most one time in seven; the margin,
compactness and persistence rules push that far lower (measured in the README).
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
from scipy import ndimage

from ..change import _read_s1, _read_s2, _rgb_db, _rgb_s2
from ..geo import AOI
from ..imagery import Grid, NoData
from ..models import Scene
from ..search import search

EFFECTS = {
    "conflict": ("burn", "disturbed"),
    "disaster": ("water", "burn", "disturbed"),
    "unrest": ("burn",),
    "fire": ("burn",),
    "flood": ("water",),
    "quake": ("disturbed",),
    "volcano": ("burn", "disturbed"),
}
NAMES = {"burn": "burnt or charred ground", "water": "new water", "disturbed": "altered ground surface"}
MIN_HA = {"burn": 0.5, "water": 1.5, "disturbed": 0.8}
MARGIN = {"burn": 3.0, "water": 3.0, "disturbed": 3.0}
MIN_PIXELS = 12
WIDEST = {"burn": 0.9, "water": 0.9, "disturbed": 0.12}  # wider "disturbance" is weather or haze
BANDS = ("blue", "green", "red", "nir", "swir16", "swir22")


@dataclass
class Finding:
    kind: str
    area_ha: float
    controls_ha: list[float]
    persists: bool | None  # None: only one image after the event
    seen: bool
    blobs: list[dict] = field(default_factory=list)
    seasonal_ha: float | None = None  # part of it that looked the same this time of year before; None = not checked

    @property
    def margin(self) -> float:
        return self.area_ha / max(max(self.controls_ha, default=0.0), 0.05)


@dataclass
class Verdict:
    source: str
    after: Scene
    before: list[Scene]
    clear: float
    findings: list[Finding]
    grid: Grid
    before_rgb: np.ndarray
    after_rgb: np.ndarray
    mask: np.ndarray

    @property
    def seen(self) -> list[Finding]:
        return [f for f in self.findings if f.seen]


def scenes(aoi: AOI, event: datetime, until: datetime, source: str, back_days: int = 75) -> tuple[list[Scene], list[Scene]]:
    """-> (after, oldest first; before, newest first), only fair comparisons."""
    found = search(aoi, event - timedelta(days=back_days), until, sources=[source], max_cloud=70 if source == "sentinel-2" else None, limit=120,
                   sort="date", min_coverage=0.9).scenes  # fmt: skip
    after = sorted((s for s in found if s.datetime >= event), key=lambda s: s.datetime)
    before = [s for s in found if s.datetime < event - timedelta(hours=6)]
    if source == "sentinel-1" and after:
        track = lambda s: (s.extra.get("orbit_state"), s.extra.get("relative_orbit"))  # noqa: E731
        by: dict = {}
        for s in before:
            by.setdefault(track(s), []).append(s)
        after = [s for s in after if len(by.get(track(s), [])) >= 3]
        if after:
            t = track(after[0])
            after, before = [s for s in after if track(s) == t], by[t]
    return after, before


def last_seasons(aoi: AOI, scene: Scene, years: int = 2, each: int = 2) -> list[Scene]:
    """The clearest images from the same weeks of earlier years (same orbit track for radar)."""
    out = []
    for y in range(1, years + 1):
        t = scene.datetime - timedelta(days=365.25 * y)
        found = search(aoi, t - timedelta(days=18), t + timedelta(days=18), sources=[scene.source],
                       max_cloud=40 if scene.source == "sentinel-2" else None, limit=40, sort="date", min_coverage=0.9).scenes  # fmt: skip
        if scene.source == "sentinel-1":
            found = [s for s in found if all(s.extra.get(k) == scene.extra.get(k) for k in ("orbit_state", "relative_orbit"))]
            found.sort(key=lambda s: abs((s.datetime - t).total_seconds()))
        else:
            found.sort(key=lambda s: ((s.cloud_cover or 0) > 10, abs((s.datetime - t).total_seconds())))
        out += found[:each]
    return out


def verify(
    aoi: AOI, layer: str, event: datetime, until: datetime, source: str = "sentinel-2", res: float | None = None
) -> Verdict:
    after, before = scenes(aoi, event, until, source)
    if not after:
        raise NoData(f"no {source} image since then")
    if len(before) < 3:
        raise NoData(f"too few earlier {source} images to judge by")
    kinds = [k for k in EFFECTS.get(layer, ()) if source == "sentinel-2" or k == "water"]
    if not kinds:
        raise NoData("radar can't show this kind of effect at 10 m")
    w, h = aoi.size_km()
    grid = Grid.for_aoi(aoi, res or (10.0 if max(w, h) <= 8 else 20.0), max_pixels=1000)
    read = _read_s2 if source == "sentinel-2" else _read_s1
    need = 0.4 if source == "sentinel-2" else 0.8

    def one(s: Scene):
        try:
            b, v = read(s, grid)
            return (s, b, v) if v.mean() >= need else None
        except Exception:  # noqa: BLE001 - one unreadable image is not fatal
            return None

    before = sorted(before, key=lambda s: (s.cloud_cover or 0) > 35)[:9]  # clearer first, newest within that
    with ThreadPoolExecutor(8) as pool:
        got_a = [x for x in pool.map(one, after[:4]) if x]
        got_b = [x for x in pool.map(one, before) if x][:6]
    if not got_a:
        raise NoData(f"{len(after)} {source} image(s) since then, all cloudy here")
    if len(got_b) < 3:
        raise NoData(f"too few clear earlier {source} images to judge by")
    past = [_features(b, v, source) for _, b, v in got_b]
    now = _features(got_a[0][1], got_a[0][2], source)
    nxt = _features(got_a[1][1], got_a[1][2], source) if len(got_a) > 1 else None
    px_ha = grid.res**2 / 1e4
    findings, mask = [], np.zeros(now["valid"].shape, bool)
    seasons: list[dict] | None = None
    for kind in kinds:
        hit = _score(kind, now, past, source)
        area = float(hit.sum()) * px_ha
        persists = _persists(kind, hit, nxt, past, source) if nxt is not None else None
        # Controls face exactly the rule the event faced. If the event had to survive into a
        # second image, a control that doesn't (one cloudy day in the past) counts for nothing.
        ctrl = []
        for i, p in enumerate(past):
            rest = past[:i] + past[i + 1 :]
            c = _score(kind, p, rest, source)
            if (
                persists
                and i > 0
                and _persists(kind, c, past[i - 1], [q for j, q in enumerate(past) if j not in (i, i - 1)], source) is False
            ):
                c = np.zeros_like(c)
            ctrl.append(float(c.sum()) * px_ha)
        clear = float(now["valid"].mean())

        def stands(h: np.ndarray) -> bool:
            a = float(h.sum()) * px_ha  # noqa: B023
            return (
                a >= MIN_HA[kind]  # noqa: B023
                and a >= MARGIN[kind] * max(ctrl) + 0.3  # noqa: B023
                and h.sum() / max(now["valid"].sum(), 1) <= WIDEST[kind]  # noqa: B023
                and persists is not False  # noqa: B023
            )

        ok, seasonal = stands(hit), None
        if ok:
            # Rice paddies flood and marshes darken every winter. Ground that looked like this in
            # the same weeks of an earlier year is the season, not the event. This only removes.
            if seasons is None:
                with ThreadPoolExecutor(8) as pool:
                    got = [x for x in pool.map(one, last_seasons(aoi, got_a[0][0])) if x]
                seasons = [_features(b, v, source) for _, b, v in got]
            if seasons:
                usual = np.any([_score(kind, y, past, source) for y in seasons], axis=0)
                usual = ndimage.binary_dilation(usual, iterations=2)
                seasonal = round(float((hit & usual).sum()) * px_ha, 1)
                hit = hit & ~usual
                ok, area = stands(hit), float(hit.sum()) * px_ha
        findings.append(
            Finding(kind, round(area, 1), [round(c, 1) for c in ctrl], persists, bool(ok), _blobs(hit, grid) if ok else [], seasonal)
        )
        if ok:
            mask |= hit
    rgb = _rgb_s2 if source == "sentinel-2" else (lambda b: _rgb_db(b["vv"]))
    return Verdict(source, got_a[0][0], [x[0] for x in got_b], clear, findings, grid, rgb(got_b[0][1]), rgb(got_a[0][1]), mask)


def _persists(kind: str, hit: np.ndarray, nxt: dict, past: list[dict], source: str) -> bool | None:
    """Is the same change still there one image later? None when that image can't tell."""
    both = hit & nxt["valid"]
    if not hit.any() or both.sum() <= 0.4 * hit.sum():
        return None
    again = ndimage.binary_dilation(_score(kind, nxt, past, source), iterations=2)
    return bool((again & both).sum() >= 0.4 * both.sum())


def _features(b: dict, valid: np.ndarray, source: str) -> dict:
    if source == "sentinel-1":
        smooth = lambda x: 10 * np.log10(np.maximum(ndimage.uniform_filter(np.nan_to_num(x), 5), 1e-6))  # noqa: E731
        return {"vv": smooth(b["vv"]).astype(np.float32), "valid": ndimage.binary_erosion(valid, iterations=2, border_value=1)}
    x = {k: np.clip(np.nan_to_num(b[k]), 0, 1.5).astype(np.float32) for k in BANDS}
    # Cloud edges and thin haze leak past the mask: widen it.
    v = ~ndimage.binary_dilation(~valid, iterations=6)
    f = {
        "nbr": (x["nir"] - x["swir22"]) / (x["nir"] + x["swir22"] + 1e-3),
        "mndwi": (x["green"] - x["swir16"]) / (x["green"] + x["swir16"] + 1e-3),
        "ndvi": (x["nir"] - x["red"]) / (x["nir"] + x["red"] + 1e-3),
        "nir": x["nir"],
        "vis": (x["blue"] + x["green"] + x["red"]) / 3,
        "stack": np.stack([x[k] for k in BANDS]),
        "valid": v,
    }
    # Whole-scene brightness shifts (sun angle, haze) are not ground change.
    med = np.array([np.median(c[v]) if v.any() else 0 for c in f["stack"]], np.float32)
    f["flat"] = f["stack"] - med[:, None, None]
    return f


def _score(kind: str, a: dict, past: list[dict], source: str) -> np.ndarray:
    """Pixels where image ``a`` shows ``kind`` and none of the past does."""
    v = np.stack([p["valid"] for p in past])
    enough = (v.sum(0) >= min(2, len(past))) & a["valid"]

    def past_of(key: str, fn) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nan_to_num(fn(np.where(v, np.stack([p[key] for p in past]), np.nan), axis=0))

    if source == "sentinel-1":
        m = (a["vv"] < -17) & (past_of("vv", np.nanmin) > -14.5) & (past_of("vv", np.nanmedian) - a["vv"] > 5)
    elif kind == "burn":
        nbr = past_of("nbr", np.nanmedian)
        m = (nbr - a["nbr"] > 0.22) & (past_of("nbr", np.nanmin) - a["nbr"] > 0.1) & (a["nbr"] < 0.12)
        m &= (a["nir"] < 0.85 * past_of("nir", np.nanmedian)) & (a["mndwi"] < 0) & (a["vis"] < 0.2)
    elif kind == "water":
        m = (a["mndwi"] > 0.05) & (past_of("mndwi", np.nanmax) < -0.08) & (a["nir"] < 0.18)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            st = np.where(v[:, None], np.stack([p["flat"] for p in past]), np.nan)
            med = np.nanmedian(st, 0)
            mad = 1.4826 * np.nanmedian(np.abs(st - med), 0)
        z = np.abs(np.nan_to_num(a["flat"] - med)) / np.maximum(np.nan_to_num(mad), 0.018)
        m = (np.sort(z, 0)[-4] > 3.5) & (a["mndwi"] < 0.1)  # at least four of six bands
        # Only ground that was bare or built and still is: crops greening or being cut are not damage.
        m &= (past_of("ndvi", np.nanmax) < 0.4) & (a["ndvi"] < 0.35)
    m &= enough
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m, np.ones((3, 3)))
    if not n:
        return m
    size = np.bincount(lab.ravel())
    size[0] = 0
    return size[lab] >= MIN_PIXELS


def _blobs(m: np.ndarray, grid: Grid, top: int = 6) -> list[dict]:
    from pyproj import Transformer

    lab, n = ndimage.label(ndimage.binary_dilation(m, iterations=2))
    tr = Transformer.from_crs(grid.crs, 4326, always_xy=True)
    out = []
    size = ndimage.sum(m, lab, range(1, n + 1))
    for k in np.argsort(-size)[:top]:
        r, c = ndimage.center_of_mass(m, lab, int(k) + 1)
        x, y = grid.transform * (c + 0.5, r + 0.5)
        lon, lat = tr.transform(x, y)
        out.append({"lat": round(lat, 5), "lon": round(lon, 5), "area_ha": round(float(size[k]) * grid.res**2 / 1e4, 2)})
    return out
