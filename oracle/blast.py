"""Blast radar: which buildings changed, seen by radar, day or night, through cloud and smoke.

Method: the pixel-wise t-test (Ballinger 2024, arXiv 2405.06323), rebuilt here on keyless data.
A standing building bounces radar back the same way on every pass, year after year. When it
collapses, that echo moves for good. For every 10 m pixel, orbit track and polarisation, the
images after the event are t-tested against a year of images before it, and the strongest
answer is averaged over about a building block.

Two additions. Quiet dates: the same test is run on pretend events in the months before,
so the threshold comes from how much this very place wobbles, not from a fixed number. And only
ground that was built up beforehand (ESA WorldCover) counts, because fields change constantly.

It needs time: at least two radar passes after the event, usually one to two weeks.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import rasterio
from scipy import ndimage

from .geo import AOI
from .imagery import Grid, NoData, read_href, resolve_href
from .models import Scene
from .search import search

BUILT = 50  # WorldCover class
MIN_BEFORE, MAX_BEFORE = 8, 24
MIN_AFTER, MAX_AFTER = 2, 2  # the newest two: older ones predate the latest destruction and blur it (measured)
MAX_TRACKS = 3
BLOCK_M = 60.0  # smoothing: about a city block
FLOOR_T = 2.6  # never call anything below this, however quiet the place is
MIN_BLOB_HA = 0.3


@dataclass
class Blast:
    aoi: AOI
    grid: Grid
    event: datetime
    after: list[str]  # dates used after the event
    before: int  # images used before it
    tracks: int
    t: np.ndarray  # smoothed change statistic
    built: np.ndarray
    threshold: float
    mask: np.ndarray
    damaged_ha: float
    quiet_ha: list[float]  # the same test on pretend events
    built_ha: float
    blobs: list[dict] = field(default_factory=list)
    before_db: np.ndarray | None = None
    after_db: np.ndarray | None = None

    @property
    def share(self) -> float:
        return self.damaged_ha / self.built_ha if self.built_ha else 0.0

    @property
    def seen(self) -> bool:
        worst = max(self.quiet_ha, default=0.0)
        return self.damaged_ha >= 0.5 and self.damaged_ha >= 3 * worst + 0.3

    def sentence(self) -> str:
        n, last = len(self.after), self.after[-1] if self.after else "?"
        worst = max(self.quiet_ha, default=0.0)
        base = f"Radar, {n} passes up to {last} against {self.before} before"
        if self.seen:
            return (
                f"{base}: about {self.damaged_ha:.1f} ha of built-up ground changed for good ({self.share:.0%} of it). "
                f"On quiet dates the same test never found more than {worst:.1f} ha. Radar shows that buildings changed, not why."
            )
        if self.damaged_ha >= 0.5:
            return f"{base}: {self.damaged_ha:.1f} ha looks changed, but quiet dates here reach {worst:.1f} ha too. No clear damage."
        return f"{base}: no block-sized damage. A single house or a hole in a roof would not show at 10 m."

    def to_dict(self) -> dict:
        return {
            "bbox": [round(v, 5) for v in self.aoi.bbox],
            "event": self.event.isoformat(timespec="minutes"),
            "after": self.after,
            "before": self.before,
            "tracks": self.tracks,
            "damaged_ha": round(self.damaged_ha, 1),
            "built_ha": round(self.built_ha, 1),
            "share": round(self.share, 3),
            "quiet_ha": [round(q, 1) for q in self.quiet_ha],
            "threshold": round(self.threshold, 2),
            "seen": bool(self.seen),
            "blobs": self.blobs,
            "text": self.sentence(),
        }


def built_mask(grid: Grid) -> np.ndarray | None:
    from .landmask import WORLDCOVER, tile_names

    out, got = np.zeros((grid.height, grid.width), bool), False
    for t in tile_names(rasterio.warp.transform_bounds(grid.crs, "EPSG:4326", *grid.bounds, densify_pts=21)):
        try:
            a = read_href(WORLDCOVER.format(tile=t), grid, [1], rasterio.enums.Resampling.nearest)[0]
        except rasterio.errors.RasterioIOError:
            continue
        got = True
        out |= a == BUILT
    return ndimage.binary_dilation(out, iterations=1) if got else None


def _stack(scenes: list[Scene], grid: Grid) -> tuple[list[datetime], dict[str, np.ndarray]]:
    """Despeckled backscatter in dB: pol -> (time, h, w)."""

    def one(s: Scene):
        got = {}
        for pol, href in (("vv", s.render.hrefs), ("vh", [s.extra.get("cross_pol")])):
            a = None
            for h in href:
                if not h:
                    continue
                x = read_href(resolve_href(h, s.render), grid, [1])[0]
                a = x if a is None else np.where(np.isfinite(a) & (a > 0), a, x)
            if a is not None:
                got[pol] = _lee(a)
        return got

    def safe(s: Scene):
        try:
            return s, one(s)
        except Exception:  # noqa: BLE001 - one unreadable pass is not fatal
            return s, {}

    with ThreadPoolExecutor(10) as pool:
        res = [(s, g) for s, g in pool.map(safe, scenes) if "vv" in g and np.isfinite(g["vv"]).mean() > 0.7]
    pols = [p for p in ("vv", "vh") if res and all(p in g for _, g in res)]
    return [s.datetime for s, _ in res], {p: np.stack([g[p] for _, g in res]) for p in pols}


def _lee(a: np.ndarray, size: int = 3, looks: float = 4.4) -> np.ndarray:
    """Lee speckle filter on power, returned in dB. Keeps bright corners (buildings) sharp."""
    ok = np.isfinite(a) & (a > 0)
    x = np.where(ok, a, 0.0)
    n = np.maximum(ndimage.uniform_filter(ok.astype(np.float32), size), 1e-3)
    m = ndimage.uniform_filter(x, size) / n
    v = np.maximum(ndimage.uniform_filter(x * x, size) / n - m * m, 0)
    cu2 = 1.0 / looks
    ci2 = v / np.maximum(m * m, 1e-12)
    w = np.clip(1 - cu2 / np.maximum(ci2, 1e-6), 0, 1)
    y = m + w * (x - m)
    return np.where(ok, 10 * np.log10(np.maximum(y, 1e-6)), np.nan).astype(np.float32)


def _t(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Absolute pooled t statistic of two (time, h, w) stacks."""
    n1, n2 = len(before), len(after)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m1, m2 = np.nanmean(before, 0), np.nanmean(after, 0)
        v1 = np.nanvar(before, 0, ddof=1)
        v2 = np.nanvar(after, 0, ddof=1) if n2 > 1 else v1
    # Few images after the event: its variance estimate is noise, so lean on the year before.
    s2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    return np.nan_to_num(np.abs(m2 - m1) / np.sqrt(np.maximum(s2, 0.15) * (1 / n1 + 1 / n2)))


def _smooth(t: np.ndarray, built: np.ndarray, res: float) -> np.ndarray:
    """Average over a block, built-up pixels only."""
    s = BLOCK_M / res / 2
    b = built.astype(np.float32)
    return np.where(built, ndimage.gaussian_filter(t * b, s) / np.maximum(ndimage.gaussian_filter(b, s), 1e-3), 0.0)


def _combine(sets: list[tuple[np.ndarray, np.ndarray]], built: np.ndarray, res: float) -> np.ndarray:
    return _smooth(np.max([_t(b, a) for b, a in sets], axis=0), built, res)


def detect_damage(
    aoi: AOI, event: datetime, until: datetime | None = None, res: float = 10.0, built: np.ndarray | None = None
) -> Blast:
    until = min(until or event + timedelta(days=60), datetime.now(timezone.utc))
    a_year = event - timedelta(days=365)
    found = search(aoi, a_year, until, sources=["sentinel-1"], limit=400, sort="date", min_coverage=0.9).scenes
    tracks: dict[tuple, list[Scene]] = defaultdict(list)
    for s in found:
        tracks[(s.extra.get("orbit_state"), s.extra.get("relative_orbit"))].append(s)
    picked = []
    for ss in tracks.values():
        ss.sort(key=lambda s: s.datetime)
        b = [s for s in ss if s.datetime < event - timedelta(hours=1)][-MAX_BEFORE:]
        a = [s for s in ss if s.datetime > event]
        if len(b) >= MIN_BEFORE and len(a) >= MIN_AFTER:
            picked.append((b, a[-MAX_AFTER:], max(len(a) - MAX_AFTER, 0)))
    if not picked:
        n = sum(s.datetime > event for s in found)
        raise NoData(f"needs {MIN_AFTER} radar passes on one track after the event and {MIN_BEFORE} before; so far {n} after")
    picked.sort(key=lambda p: -min(len(p[1]), 4) * 100 - len(p[0]))
    w, h = aoi.size_km()
    grid = Grid.for_aoi(aoi, res, max_pixels=700)
    if built is None:
        built = built_mask(grid)
    if built is None:
        raise NoData("the land-cover map that says where buildings are could not be read")
    px_ha = grid.res**2 / 1e4
    if built.sum() * px_ha < 2:
        raise NoData("there is hardly anything built here, so there is no building damage to look for")
    stacks, gap = [], 0
    for b, a, skipped in picked[:MAX_TRACKS]:
        times, st = _stack([*b, *a], grid)
        k = sum(t < event for t in times)
        if k >= MIN_BEFORE and len(times) - k >= MIN_AFTER:
            stacks.append((times, st, k))
            gap = max(gap, skipped)
    if not stacks:
        raise NoData("too many radar passes could not be read")

    now = _combine([(x[:k], x[k:]) for _, st, k in stacks for x in st.values()], built, grid.res)
    # Quiet dates: pretend the event happened earlier, with as many passes "after" it and the
    # same wait before them, so the seasons get the same chance to fool the test.
    quiet = []
    for back in (1, 2, 3, 4):
        sets = []
        for times, st, k in stacks:
            m = len(times) - k
            end = k - (back - 1) * m
            cut = max(end - m - gap, MIN_BEFORE - 2)
            if end - m >= cut:
                sets += [(x[:cut], x[end - m : end]) for x in st.values()]
        if sets:
            quiet.append(_combine(sets, built, grid.res))
    if not quiet:
        # Many passes after, few before: use fewer "after" passes for the pretend events.
        sets = [(x[: k - 2], x[k - 2 : k]) for _, st, k in stacks for x in st.values()]
        quiet.append(_combine(sets, built, grid.res))
    thr = max(FLOOR_T, float(np.quantile(np.concatenate([q[built] for q in quiet]), 0.995)))

    def patches(t: np.ndarray) -> np.ndarray:
        m = (t > thr) & built
        lab, n = ndimage.label(m, np.ones((3, 3)))
        if not n:
            return m
        size = np.bincount(lab.ravel())
        size[0] = 0
        return size[lab] * px_ha >= MIN_BLOB_HA

    mask = patches(now)
    b0 = max(stacks, key=lambda s: len(s[0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pre, post = np.nanmean(b0[1]["vv"][: b0[2]], 0), np.nanmean(b0[1]["vv"][b0[2] :], 0)
    from .live.verify import _blobs

    dates = sorted({t.date().isoformat() for times, _, k in stacks for t in times[k:]})
    return Blast(
        aoi, grid, event, dates, sum(k for _, _, k in stacks), len(stacks), now, built, thr, mask, float(mask.sum()) * px_ha,
        [float(patches(q).sum()) * px_ha for q in quiet], float(built.sum()) * px_ha, _blobs(mask, grid, 12), pre, post,
    )  # fmt: skip


def picture(b: Blast) -> tuple[np.ndarray, np.ndarray]:
    """Radar before and after the event as uint8 RGB; bright is what bounces radar back."""

    def grey(db: np.ndarray) -> np.ndarray:
        g = np.clip((np.nan_to_num(db, nan=-25) + 18) / 22, 0, 1) ** 0.9 * 235
        return np.repeat(g[..., None], 3, -1).astype(np.uint8)

    return grey(b.before_db), grey(b.after_db)
