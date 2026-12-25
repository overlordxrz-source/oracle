"""Does the horizon in a picture match the hills at the claimed place?

The ridge line is as good as a fingerprint. Oracle draws the horizon you would see from the
claimed spot, all the way round, from free elevation data, finds the line between sky and land
in the picture, and slides one along the other over every direction and zoom.

A best match always exists, so the score alone means nothing. The same picture is also matched
against horizons from places tens of kilometres around. Only when the claimed place clearly
beats those does the horizon count for it. Flat country, buildings and trees make the test
useless, and it then says so.
"""

from __future__ import annotations

import io
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
from scipy import ndimage

from .config import CACHE_DIR, USER_AGENT
from .http import log

TILES = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
SKY_MODEL = "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx"  # MIT
EARTH_R = 6_371_000.0
REFRACTION = 0.13
AZ_STEP = 0.2  # degrees
FOVS = tuple(float(f) for f in np.geomspace(25, 112, 38))
# (how far, km; terrain zoom) from near to far
MAX_ROLL = 5.0  # degrees; people hold cameras roughly level
RINGS = ((0.05, 6, 13), (6, 25, 11), (25, 120, 9))


@lru_cache(maxsize=1)
def _http() -> httpx.Client:
    return httpx.Client(timeout=30, headers={"User-Agent": USER_AGENT}, limits=httpx.Limits(max_connections=32, max_keepalive_connections=32))


@lru_cache(maxsize=900)
def _tile(z: int, x: int, y: int) -> np.ndarray:
    x %= 2**z
    p = CACHE_DIR / "terrain" / f"{z}-{x}-{y}.png"
    if p.exists():
        b = p.read_bytes()
    else:
        r = _http().get(TILES.format(z=z, x=x, y=y))
        if r.status_code != 200:
            return np.zeros((256, 256), np.float32)
        b = r.content
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{threading.get_ident()}")
        tmp.write_bytes(b)
        tmp.replace(p)
    a = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), np.float32)
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


def heights(lat: np.ndarray, lon: np.ndarray, z: int) -> np.ndarray:
    """Ground height in metres at many points."""
    n = 256 * 2**z
    px = (lon + 180) / 360 * n
    s = np.sin(np.radians(np.clip(lat, -85, 85)))
    py = (0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    x0, x1, y0, y1 = (int(v) for v in (px.min() // 256, px.max() // 256, py.min() // 256, py.max() // 256))
    tiles = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    with ThreadPoolExecutor(16) as pool:
        got = list(pool.map(lambda t: _tile(z, *t), tiles))
    w = x1 - x0 + 1
    full = np.vstack([np.hstack(got[i : i + w]) for i in range(0, len(got), w)])
    return ndimage.map_coordinates(full, [py - y0 * 256 - 0.5, px - x0 * 256 - 0.5], order=1, mode="nearest")


@lru_cache(maxsize=400)
def horizon(lat: float, lon: float, eye_m: float = 3.0, step: float = AZ_STEP) -> np.ndarray:
    """Elevation angle of the skyline in degrees, clockwise from north, every ``step`` degrees."""
    az = np.radians(np.arange(0, 360, step))
    # The highest ground within 60 m: a photographer stands on the edge, not in the ditch.
    k = np.linspace(-60, 60, 5)
    gy, gx = np.meshgrid(k, k)
    here = float(heights(lat + gy / 110_574, lon + gx / (111_320 * math.cos(math.radians(lat))), 13).max()) + eye_m
    best = np.full(az.shape, -90.0)
    for a, b, z in RINGS:
        cell = 156_543 * math.cos(math.radians(lat)) / 2**z
        d = [a * 1000]
        while d[-1] < b * 1000:
            d.append(d[-1] + max(cell, d[-1] * 0.012))
        d = np.array(d)
        la = lat + np.outer(d, np.cos(az)) / 110_574
        lo = lon + np.outer(d, np.sin(az)) / (111_320 * np.cos(np.radians(la)))
        drop = d**2 * (1 - REFRACTION) / (2 * EARTH_R)
        ang = np.degrees(np.arctan2(heights(la, lo, z) - drop[:, None] - here, d[:, None]))
        best = np.maximum(best, ang.max(0))
    return best


# --------------------------------------------------------------------------- the line in the picture


@dataclass
class Ridge:
    y: np.ndarray  # row of the skyline per column, in picture widths, up is positive
    ok: np.ndarray  # columns where there really is an edge between sky and land
    size: tuple[int, int]

    @property
    def share(self) -> float:
        return float(self.ok.mean())

    @property
    def relief(self) -> float:
        """How much the line goes up and down, as a share of the picture's width."""
        if not self.ok.any():
            return 0.0
        y = self.y[self.ok]
        return float(np.std(y - np.polyval(np.polyfit(np.flatnonzero(self.ok), y, 1), np.flatnonzero(self.ok))))


_net = None
_net_lock = threading.Lock()


def sky(im: Image.Image) -> np.ndarray:
    """Mask of the sky (width 480), from a small open segmentation network."""
    global _net
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("reading the skyline needs OpenCV: pip install opencv-python-headless") from exc
    with _net_lock:
        if _net is None:
            _net = cv2.dnn.readNetFromONNX(str(_weights()))
        a = np.asarray(im.convert("RGB").resize((320, 320), Image.Resampling.BILINEAR), np.float32) / 255
        a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        _net.setInput(a.transpose(2, 0, 1)[None])
        m = np.squeeze(_net.forward())
    h = max(1, round(im.height * 480 / im.width))
    return np.asarray(Image.fromarray(np.clip(m, 0, 1).astype(np.float32)).resize((480, h), Image.Resampling.BILINEAR)) > 0.5


def _weights() -> Path:
    p = CACHE_DIR / "models" / "skyseg.onnx"
    if not p.exists():
        log("  downloading the sky model (176 MB, once)")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        with httpx.stream("GET", SKY_MODEL, timeout=120, follow_redirects=True) as r, tmp.open("wb") as f:
            r.raise_for_status()
            for b in r.iter_bytes(1 << 20):
                f.write(b)
        tmp.replace(p)
    return p


def ridge_of(m: np.ndarray) -> Ridge:
    """The skyline of a sky mask: in each column, where the sky that starts at the top edge ends."""
    h, w = m.shape
    y = np.where(m.all(0), h, np.argmin(m, axis=0))
    ok = m[: max(2, h // 50)].any(0) & (y > 1) & (y < h - 2)
    # Poles, wires and lone trees are spikes; hills are not.
    smooth = ndimage.median_filter(y.astype(float), 15, mode="nearest")
    ok &= np.abs(y - smooth) < 0.02 * w
    return Ridge((h / 2 - smooth) / w, ok, (w, h))


# --------------------------------------------------------------------------- matching


@dataclass
class Fit:
    error: float  # leftover mismatch, degrees
    r2: float  # how much of the line's shape the terrain explains
    azimuth: float
    fov: float
    tilt: float = 0.0
    roll: float = 0.0


def match(r: Ridge, hz: np.ndarray, step: float = AZ_STEP) -> Fit:
    """Best direction and field of view for a ridge on a full-circle horizon: coarse, then fine."""
    if r.ok.sum() < 60:
        return Fit(9e9, -1.0, 0.0, 0.0)
    ring = np.concatenate([hz, hz])  # wraps around north
    rough = _search(r, ring, step, FOVS, np.arange(0, 360, 2 * step))
    if rough.r2 < 0:
        return rough
    near = np.arange(-2 * step, 2 * step + 1e-6, step / 4)
    fine = _search(r, ring, step, [rough.fov * k for k in (0.96, 0.98, 0.99, 1.0, 1.01, 1.02, 1.04)], (rough.azimuth + near) % 360)
    return max(rough, fine, key=lambda f: f.r2)


def _search(r: Ridge, ring: np.ndarray, step: float, fovs, azimuths: np.ndarray) -> Fit:
    x, ok = np.linspace(-0.5, 0.5, len(r.y)), r.ok
    best = Fit(9e9, -1.0, 0.0, 0.0)
    for fov in fovs:
        f = 0.5 / math.tan(math.radians(fov / 2))
        off = np.degrees(np.arctan(x / f))
        # Angle above the picture's middle; tilt and a little roll are fitted out linearly.
        obs = np.degrees(np.arctan(r.y / f * np.cos(np.radians(off))))
        grid = np.linspace(off[0], off[-1], min(max(24, int(fov / step / 3)), 160))
        grid = grid[np.interp(grid, off, ok.astype(float)) > 0.99]
        if len(grid) < 20:
            continue
        o = np.interp(grid, off[ok], obs[ok])
        c = grid - grid.mean()
        c2 = float(c @ c)
        so, o0 = float(o @ c) / c2, o - o.mean()
        o0 = o0 - so * c
        at = ((azimuths[:, None] + grid[None]) % 360) / step
        k = at.astype(int)
        t = ring[k] + (at - k) * (ring[k + 1] - ring[k])
        st = (t @ c) / c2
        t0 = t - t.mean(1, keepdims=True) - st[:, None] * c
        rms = np.sqrt(np.mean((t0 - o0) ** 2, 1))
        # Explained share of what there is to explain, on both sides: flat on flat is no match.
        r2 = 1 - (rms**2) / np.maximum(np.maximum(o0.var(), t0.var(1)), 0.01)
        r2 = np.where(np.abs(so - st) < math.tan(math.radians(MAX_ROLL)), r2, -1.0)
        i = int(r2.argmax())
        if r2[i] > best.r2:
            slope = so - float(st[i])
            tilt = float(o.mean() - t[i].mean()) - slope * float(grid.mean())
            best = Fit(float(rms[i]), float(r2[i]), float(azimuths[i]), float(fov), tilt, math.degrees(math.atan(slope)))
    return best


@dataclass
class Verdict:
    status: str  # note | unclear: never evidence for or against a place
    text: str
    fit: Fit | None = None
    beats: float | None = None  # share of the other places that match worse
    controls: list[float] = field(default_factory=list)
    ridge: Ridge | None = None
    horizon: np.ndarray | None = None


def controls(lat: float, lon: float, n: int = 40, seed: int = 7) -> list[tuple[float, float]]:
    """Other places in the same kind of country, 15 to 80 km away."""
    lat, lon = round(lat, 1), round(lon, 1)  # neighbours share their controls, so a second check is quick
    rng = np.random.default_rng(seed)
    d, a = rng.uniform(15, 80, n), rng.uniform(0, 2 * math.pi, n)
    return [(lat + float(x * math.cos(b)) / 110.574, lon + float(x * math.sin(b)) / (111.32 * math.cos(math.radians(lat)))) for x, b in zip(d, a, strict=True)]


def overlay(v: Verdict) -> tuple[list, list]:
    """(line found in the picture, line the terrain predicts) as [x, y] shares of the picture."""
    r, w, h = v.ridge, *v.ridge.size
    row = lambda y: float((h / 2 - y * w) / h)
    seen = [[round(i / w, 3), round(row(r.y[i]), 3)] for i in range(0, w, 6) if r.ok[i]]
    x = np.linspace(-0.5, 0.5, 81)
    f = 0.5 / math.tan(math.radians(v.fit.fov / 2))
    off = np.degrees(np.arctan(x / f))
    hz = v.horizon[(round(v.fit.azimuth / AZ_STEP) + np.round(off / AZ_STEP).astype(int)) % len(v.horizon)]
    ang = hz + v.fit.tilt + math.tan(math.radians(v.fit.roll)) * off
    y = np.tan(np.radians(ang)) * f / np.cos(np.radians(off))
    return seen, [[round(float(a) + 0.5, 3), round(row(b), 3)] for a, b in zip(x, y, strict=True)]


def check(im: Image.Image, lat: float, lon: float, n_controls: int = 0) -> Verdict:
    return check_ridge(ridge_of(sky(im)), lat, lon, n_controls)


def check_ridge(r: Ridge, lat: float, lon: float, n_controls: int = 0) -> Verdict:
    """Lay the terrain seen from the claimed place over the picture's skyline.

    This is a drawing for a person to judge, not a vote. On open street photos with known positions
    the score alone recognised a wrong place about as often as the true one (``n_controls`` > 0
    repeats that measurement against other places nearby).
    """
    if r.share < 0.5:
        return Verdict("unclear", "No clean line between sky and land in this picture, so the horizon can't be used.", ridge=r)
    if r.relief < 0.004:
        return Verdict("unclear", "The horizon is too flat to tell one place from another.", ridge=r)

    # The claimed position is rarely exact, so a few steps around it are tried too.
    def best(la: float, lo: float) -> tuple[Fit, np.ndarray]:
        k = 1 / (111.32 * math.cos(math.radians(la)))
        hs = [horizon(la + dy / 110.574, lo + dx * k) for dy, dx in ((0, 0), (0.2, 0), (-0.1, 0.17))]
        return max(((match(r, h), h) for h in hs), key=lambda f: f[0].r2)

    with ThreadPoolExecutor(4) as pool:
        (fit, hz), *rest = pool.map(lambda p: best(*p), [(lat, lon), *controls(lat, lon, n_controls)])
    if fit.r2 <= 0:
        return Verdict("unclear", "The line between sky and land in this picture is nothing like the hills there. Buildings, trees or captions can cause that.", ridge=r)
    others = [f.r2 for f, _ in rest]
    beats = float(np.mean([fit.r2 > o for o in others])) if others else None
    text = f"The real terrain is drawn over the picture in its best position (looking {compass(fit.azimuth)}). Compare the two lines yourself: hills in many places can be made to fit, so this doesn't count towards the verdict."
    return Verdict("note", text, fit, beats, [round(o, 3) for o in others], r, hz)


def compass(az: float) -> str:
    return ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")[round(az / 45) % 8]
