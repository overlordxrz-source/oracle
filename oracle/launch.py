"""Launch Watch: rocket plumes seen from weather satellites.

A big rocket leaves a hot, wet plume above the weather. In the water-vapour band (6.2 um), which sees
only the cold upper air, it is a bright dot for two or three minutes where nothing was a moment ago.
Two geostationary fleets publish every frame, free and without a key: NOAA's GOES (Americas) and, for
East Asia, Japan's Himawari and South Korea's GEO-KOMPSAT-2A, which images its own region every two minutes.

A detection needs a small warm spot in the water-vapour band that is new, stands out from the ring
around it, and is also there in the 3.8 um heat band. Thunderstorm edges are larger or already there.

Honest limits: a frame must fall inside the plume's short life, so many launches are missed; no
open source without a key covers Europe, the Middle East or Africa; a spot says "something hot rose
here", not what it was.
"""

from __future__ import annotations

import bz2
import io
import math
import re
import struct
from collections import OrderedDict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
from scipy.ndimage import maximum_filter

from .config import USER_AGENT

HALF = 150  # crop half-width in 2 km pixels: about 300 km each way
BANDS = {"vapour": {"goes": 8, "him": 8, "gk2a": "wv063"}, "heat": {"goes": 7, "him": 7, "gk2a": "sw038"}}
VAPOUR_K, HEAT_K = 6.0, 6.0  # how far above ring and past; fitted on 2025 launches, see README

NEAR_KM = 200  # a rocket is within this of its pad while its plume still shows

# name, latitude, longitude, satellites that see it
PADS: dict[str, tuple[str, float, float, tuple[str, ...]]] = {
    "canaveral": ("Cape Canaveral", 28.55, -80.6, ("goes19", "goes18")),
    "vandenberg": ("Vandenberg", 34.65, -120.6, ("goes18", "goes19")),
    "starbase": ("Starbase, Texas", 26.0, -97.16, ("goes19", "goes18")),
    "wallops": ("Wallops Island", 37.84, -75.48, ("goes19",)),
    "kourou": ("Kourou, French Guiana", 5.24, -52.77, ("goes19",)),
    "mahia": ("Mahia, New Zealand", -39.26, 177.86, ("goes18", "him9")),
    "jiuquan": ("Jiuquan, China", 40.96, 100.29, ("him9", "gk2a")),
    "taiyuan": ("Taiyuan, China", 38.85, 111.61, ("him9", "gk2a")),
    "xichang": ("Xichang, China", 28.25, 102.03, ("him9", "gk2a")),
    "wenchang": ("Wenchang, China", 19.61, 110.95, ("him9", "gk2a")),
    "haiyang": ("Yellow Sea launch ships", 36.5, 121.5, ("gk2a", "him9")),
    "tanegashima": ("Tanegashima, Japan", 30.4, 130.97, ("him9", "gk2a")),
    "naro": ("Naro, South Korea", 34.43, 127.54, ("gk2a", "him9")),
    "vostochny": ("Vostochny, Russia", 51.88, 128.33, ("him9", "gk2a")),
    "northkorea": ("North Korea", 39.4, 126.6, ("gk2a", "him9")),
}


@dataclass
class Frame:
    sat: str
    scene: str
    t: datetime  # when this part of the picture was taken
    T: np.ndarray  # brightness temperature, kelvin
    lat: np.ndarray
    lon: np.ndarray


@dataclass
class Plume:
    t: str
    lat: float
    lon: float
    sat: str
    scene: str
    vapour_k: float
    heat_k: float
    pad: str = ""
    km_from_pad: float | None = None

    def dict(self) -> dict:
        return asdict(self)


# ---- reading ---------------------------------------------------------------------------------


class Ranged(io.RawIOBase):
    """A remote file read in blocks, so a 25 MB picture costs a few hundred kilobytes."""

    BLOCK = 1 << 17

    def __init__(self, client: httpx.Client, url: str, size: int):
        self.c, self.url, self.n, self.p, self.got = client, url, size, 0, 0
        self.blocks: dict[int, bytes] = {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.p

    def seek(self, o, whence=0):
        self.p = o if whence == 0 else self.p + o if whence == 1 else self.n + o
        return self.p

    def readinto(self, buf):
        n = min(len(buf), self.n - self.p)
        if n <= 0:
            return 0
        a, z = self.p // self.BLOCK, (self.p + n - 1) // self.BLOCK
        self.fill([i for i in range(a, z + 1)])
        data = b"".join(self.blocks[i] for i in range(a, z + 1))[self.p - a * self.BLOCK :][:n]
        buf[: len(data)] = data
        self.p += len(data)
        return len(data)

    def fill(self, want: list[int]) -> None:
        miss = [i for i in want if i not in self.blocks and i * self.BLOCK < self.n]
        if miss:
            lo, hi = miss[0] * self.BLOCK, min(self.n, (miss[-1] + 1) * self.BLOCK)
            r = self.c.get(self.url, headers={"Range": f"bytes={lo}-{hi - 1}"})
            r.raise_for_status()
            if r.status_code != 206 and lo:
                raise httpx.HTTPError("server ignored the byte range")
            self.got += len(r.content)
            for i in range(miss[0], miss[-1] + 1):
                self.blocks[i] = r.content[i * self.BLOCK - lo : (i + 1) * self.BLOCK - lo]


def client() -> httpx.Client:
    return httpx.Client(timeout=40, headers={"User-Agent": USER_AGENT}, limits=httpx.Limits(max_connections=24))


def _listing(c: httpx.Client, bucket: str, prefix: str) -> list[tuple[str, int]]:
    out, token = [], None
    for _ in range(6):
        p = {"list-type": 2, "prefix": prefix} | ({"continuation-token": token} if token else {})
        r = c.get(f"https://{bucket}.s3.amazonaws.com/", params=p)
        r.raise_for_status()
        out += zip(re.findall("<Key>(.*?)</Key>", r.text), map(int, re.findall(r"<Size>(\d+)</Size>", r.text)), strict=True)
        m = re.search("<NextContinuationToken>(.*?)</NextContinuationToken>", r.text)
        if not m:
            break
        token = m[1]
    return out


def angles(lat, lon, lon0: float, req: float, rpol: float, dist: float):
    """Where a ground point falls in a geostationary camera: degrees-in, radians-out, x east, y north."""
    la, dl = np.radians(lat), np.radians(np.asarray(lon) - lon0)
    e2 = 1 - (rpol / req) ** 2
    pc = np.arctan((rpol / req) ** 2 * np.tan(la))
    rc = rpol / np.sqrt(1 - e2 * np.cos(pc) ** 2)
    sx = dist - rc * np.cos(pc) * np.cos(dl)
    sy = rc * np.cos(pc) * np.sin(dl)
    sz = rc * np.sin(pc)
    return sx, sy, sz


def ground(sx_over: tuple[np.ndarray, np.ndarray], lon0: float, req: float, rpol: float, dist: float, sweep: str):
    """The inverse: camera angles to latitude and longitude; NaN off the Earth."""
    x, y = sx_over
    if sweep == "x":  # GOES
        ux, uy, uz = np.cos(x) * np.cos(y), np.sin(x), np.cos(x) * np.sin(y)
    else:
        ux, uy, uz = np.cos(x) * np.cos(y), np.sin(x) * np.cos(y), np.sin(y)
    k = (req / rpol) ** 2
    a, b, c = ux**2 + uy**2 + k * uz**2, -2 * dist * ux, dist**2 - req**2
    disc = b * b - 4 * a * c
    with np.errstate(invalid="ignore"):
        r = (-b - np.sqrt(disc)) / (2 * a)
        px, py, pz = dist - r * ux, r * uy, r * uz
        lat = np.degrees(np.arctan(k * pz / np.hypot(px, py)))
        lon = (lon0 + np.degrees(np.arctan2(py, px)) + 180) % 360 - 180
    return lat, lon


def _window(xs, ys, X, Y) -> tuple[slice, slice] | None:
    i, j = int(np.abs(ys - Y).argmin()), int(np.abs(xs - X).argmin())
    if abs(ys[i] - Y) > 1e-4 or abs(xs[j] - X) > 1e-4:
        return None
    return slice(max(0, i - HALF), i + HALF), slice(max(0, j - HALF), j + HALF)


def read_goes(f, lat: float, lon: float, sat: str, scene: str) -> Frame | None:
    import h5py

    with h5py.File(f) as h:
        g = {
            k: float(np.ravel(v)[0])
            for k, v in h["goes_imager_projection"].attrs.items()
            if np.size(v) == 1 and not isinstance(v, bytes)
        }
        req, rpol = g["semi_major_axis"], g["semi_minor_axis"]
        dist, lon0 = g["perspective_point_height"] + req, g["longitude_of_projection_origin"]
        sx, sy, sz = angles(lat, lon, lon0, req, rpol, dist)
        X, Y = math.asin(sy / math.sqrt(sx**2 + sy**2 + sz**2)), math.atan(sz / sx)
        xs, ys = (h[v][:] * h[v].attrs["scale_factor"][0] + h[v].attrs["add_offset"][0] for v in "xy")
        w = _window(xs, ys, X, Y)
        if w is None:
            return None
        a = h["Rad"].attrs
        L = h["Rad"][w].astype(float) * a["scale_factor"][0] + a["add_offset"][0]
        k = {n: float(h[n][()]) for n in ("planck_fk1", "planck_fk2", "planck_bc1", "planck_bc2")}
        T = (k["planck_fk2"] / np.log(k["planck_fk1"] / np.maximum(L, 1e-4) + 1) - k["planck_bc1"]) / k["planck_bc2"]
        T[h["DQF"][w] > 1] = np.nan
        t0, t1 = h["time_bounds"][:]
        frac = (w[0].start + w[0].stop) / 2 / len(ys)
    t = datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(seconds=float(t0 + frac * (t1 - t0)))
    la, lo = ground(np.meshgrid(xs[w[1]], ys[w[0]]), lon0, req, rpol, dist, "x")
    return Frame(sat, scene, t, T, la, lo)


def read_gk2a(f, lat: float, lon: float, scene: str) -> Frame | None:
    import h5py

    with h5py.File(f) as h:
        a = {k: (v if isinstance(v, bytes | str) else float(np.ravel(v)[0])) for k, v in h.attrs.items() if np.size(v) == 1}
        req, rpol, dist, lon0 = (
            a["earth_equatorial_radius"],
            a["earth_polar_radius"],
            a["nominal_satellite_height"],
            math.degrees(a["sub_longitude"]),
        )
        ny, nx = h["image_pixel_values"].shape
        s = 65536 * math.radians(1)  # cfac counts 2^16 steps per degree
        xs = (np.arange(nx) + 1 - a["coff"]) * s / a["cfac"]
        ys = (np.arange(ny) + 1 - a["loff"]) * s / a["lfac"]
        sx, sy, sz = angles(lat, lon, lon0, req, rpol, dist)
        X, Y = math.atan(sy / sx), math.asin(sz / math.sqrt(sx**2 + sy**2 + sz**2))
        w = _window(xs, ys, X, Y)
        if w is None:
            return None
        d = h["image_pixel_values"][w]
        L = (d & 0x3FFF) * a["DN_to_Radiance_Gain"] + a["DN_to_Radiance_Offset"]
        lam = a["channel_center_wavelength"]
        lam = float(lam) if not isinstance(lam, float) else lam
        T = _planck(np.maximum(L, 1e-6), lam, wavenumber=True)
        T = a["Teff_to_Tbb_c0"] + a["Teff_to_Tbb_c1"] * T + a["Teff_to_Tbb_c2"] * T * T
        T[(d >> 14) >= 2] = np.nan
        frac = (w[0].start + w[0].stop) / 2 / ny
        t = datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(
            seconds=a["observation_start_time"] + frac * (a["observation_end_time"] - a["observation_start_time"])
        )
    la, lo = ground(np.meshgrid(xs[w[1]], ys[w[0]]), lon0, req, rpol, dist, "y")
    return Frame("gk2a", scene, t, T, la, lo)


def _planck(L, lam_um: float, wavenumber: bool = False):
    h, c, k = 6.62607e-34, 2.99792458e8, 1.380649e-23
    if wavenumber:  # mW / (m2 sr cm-1)
        nu = 1e4 / lam_um * 100  # per metre
        return h * c * nu / k / np.log(2 * h * c * c * nu**3 / (L * 1e-5) + 1)
    lam = lam_um * 1e-6  # W / (m2 sr um)
    return h * c / (k * lam) / np.log(2 * h * c * c / (lam**5 * L * 1e6) + 1)


def read_himawari(raw: bytes, lat: float, lon: float, scene: str) -> Frame | None:
    """One Himawari Standard Data file (a whole small scene, or one of ten strips of the disc)."""
    b, blocks = bz2.decompress(raw), {}
    p = 0
    for _ in range(9):
        n = struct.unpack_from("<H", b, p + 1)[0]
        blocks[b[p]] = p
        p += n
    head = struct.unpack_from("<I", b, 70)[0]
    bits, nx, ny = struct.unpack_from("<HHH", b, blocks[2] + 3)
    lon0, cfac, lfac, coff, loff, dist, req, rpol = struct.unpack_from("<dIIffddd", b, blocks[3] + 3)
    req, rpol, dist = req * 1e3, rpol * 1e3, dist * 1e3
    lam, _, bad, out, gain, off, c0, c1, c2 = struct.unpack_from("<dHHHddddd", b, blocks[5] + 5)
    first = struct.unpack_from("<H", b, blocks[7] + 5)[0]
    k = 65536 * math.radians(1)
    xs = (np.arange(nx) + 1 - coff) * k / cfac
    ys = -(np.arange(ny) + first - loff) * k / lfac
    sx, sy, sz = angles(lat, lon, lon0, req, rpol, dist)
    X, Y = math.atan(sy / sx), math.asin(sz / math.sqrt(sx**2 + sy**2 + sz**2))
    w = _window(xs, ys, X, Y)
    if w is None:
        return None
    d = np.frombuffer(b, "<u2", nx * ny, head).reshape(ny, nx)[w]
    T = _planck(np.maximum(d * gain + off, 1e-6), lam)
    T = c0 + c1 * T + c2 * T * T
    T[(d == bad) | (d == out)] = np.nan
    q = blocks[9]
    n = struct.unpack_from("<H", b, q + 3)[0]
    rows = np.array([struct.unpack_from("<Hd", b, q + 5 + 10 * i) for i in range(n)])
    mjd = float(np.interp(first + (w[0].start + w[0].stop) / 2, rows[:, 0], rows[:, 1]))
    t = datetime(1858, 11, 17, tzinfo=timezone.utc) + timedelta(days=mjd)
    la, lo = ground(np.meshgrid(xs[w[1]], ys[w[0]]), lon0, req, rpol, dist, "y")
    return Frame("him9", scene, t, T, la, lo)


# ---- which pictures --------------------------------------------------------------------------


def _hours(a: datetime, b: datetime) -> list[datetime]:
    h = a.replace(minute=0, second=0, microsecond=0)
    out = []
    while h <= b:
        out.append(h)
        h += timedelta(hours=1)
    return out


class Reader:
    def __init__(self, c: httpx.Client | None = None):
        self.c = c or client()
        self.cache: OrderedDict = OrderedDict()
        self.habits: dict = {}  # which blocks each kind of file turned out to need

    def _ls(self, bucket: str, prefix: str, final: bool):
        k = (bucket, prefix)
        if k in self.cache:
            return self.cache[k]
        v = _listing(self.c, bucket, prefix)
        if final:
            self.cache[k] = v
            while len(self.cache) > 4000:
                self.cache.popitem(last=False)
        return v

    def keys(self, sat: str, band: str, a: datetime, b: datetime) -> list[tuple[str, str, int, str, datetime]]:
        """(bucket, key, size, scene, nominal start) for every picture that starts in [a, b]."""
        out, old = [], datetime.now(timezone.utc) - timedelta(hours=2)
        for h in _hours(a, b):
            if sat.startswith("goes"):
                bucket, n = f"noaa-{sat}", BANDS[band]["goes"]
                for scene in ("RadC", "RadF", "RadM1", "RadM2"):
                    folder = scene[:4]
                    p = f"ABI-L1b-{folder}/{h:%Y/%j/%H}/OR_ABI-L1b-{scene}-M6C{n:02d}_"
                    for k, s in self._ls(bucket, p, h < old):
                        t = datetime.strptime(re.search(r"_s(\d{13})", k)[1], "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
                        out.append((bucket, k, s, scene, t))
            elif sat == "gk2a":
                for scene, tag in (("LA", "la"), ("FD", "fd")):
                    p = f"AMI/L1B/{scene}/{h:%Y%m/%d/%H}/gk2a_ami_le1b_{BANDS[band]['gk2a']}_{tag}020ge_"
                    for k, s in self._ls("noaa-gk2a-pds", p, h < old):
                        t = datetime.strptime(k[-15:-3], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
                        out.append(("noaa-gk2a-pds", k, s, scene, t))
        if sat == "him9":
            t = a.replace(minute=a.minute // 10 * 10, second=0, microsecond=0)
            while t <= b:
                for folder, tag in (("FLDK", "FLDK"), ("Japan", "JP"), ("Target", "R3")):
                    p = f"AHI-L1b-{folder}/{t:%Y/%m/%d/%H%M}/HS_H09_{t:%Y%m%d_%H%M}_B{BANDS[band]['him']:02d}_{tag}"
                    for k, s in self._ls("noaa-himawari9", p, t < old):
                        out.append(("noaa-himawari9", k, s, folder, t))
                t += timedelta(minutes=10)
        return [o for o in out if a <= o[4] <= b]

    def frame(self, key, lat: float, lon: float) -> Frame | None:
        bucket, k, size, scene, _ = key
        url = f"https://{bucket}.s3.amazonaws.com/{k}"
        if bucket != "noaa-himawari9":
            # h5py reads one file at a time, so fetch what the last file of this kind needed beforehand
            f, kind = (
                Ranged(self.c, url, size),
                (bucket, scene, k.split("_s20")[0][-3:] + k[-30:-17] * (bucket == "noaa-gk2a-pds"), round(lat, 2), round(lon, 2)),
            )
            for run in self.habits.get(kind, [list(range(size // f.BLOCK + 1)) if size < 1.2e6 else [0]]):
                f.fill(run)
            buf = io.BufferedReader(f, 1 << 16)
            fr = read_goes(buf, lat, lon, bucket[5:], scene) if bucket != "noaa-gk2a-pds" else read_gk2a(buf, lat, lon, scene)
            used = sorted(f.blocks)
            self.habits[kind] = [[i for i in used if i < 2], *([i] for i in used if i >= 2)]
            return fr
        r = self.c.get(url)
        r.raise_for_status()
        return read_himawari(r.content, lat, lon, scene)

    def frames(self, sat: str, band: str, lat: float, lon: float, a: datetime, b: datetime, workers: int = 8) -> list[Frame]:
        ks = self.keys(sat, band, a, b)
        if sat == "him9":  # only the strip of the disc that holds the place
            _, _, sz = angles(lat, lon, 140.7, 6378137.0, 6356752.3, 42164000.0)
            strip = int(np.clip((1 - sz / 6.40e6 * 0.985) / 2 * 10 + 1, 1, 10))
            ks = [k for k in ks if k[3] != "FLDK" or int(k[1][-12:-10]) == strip]

        def one(k):
            try:
                return self.frame(k, lat, lon)
            except (httpx.HTTPError, OSError, KeyError, ValueError, struct.error):
                return None

        with ThreadPoolExecutor(workers) as ex:
            got = [f for f in ex.map(one, ks) if f is not None and np.isfinite(f.T).mean() > 0.3]
        return sorted(got, key=lambda f: f.t)


# ---- finding ---------------------------------------------------------------------------------


_yy, _xx = np.mgrid[-8:9, -8:9]
_ring = np.argwhere((np.hypot(_yy, _xx) >= 5) & (np.hypot(_yy, _xx) <= 8)) - 8


def excess(now: np.ndarray, before: list[np.ndarray], keep: int = 60) -> np.ndarray:
    """How much warmer each pixel is than its own recent past and than the ring around it.

    The ring is only worked out for the pixels that warmed the most; the rest stay at -99."""
    good = np.isfinite(now)
    T = np.where(good, now, np.nanmedian(now))
    past = np.max([maximum_filter(np.where(np.isfinite(p), p, 999.0), 5) for p in before], axis=0)
    new = np.where(good, T - past, -99.0)
    top = np.argpartition(new, -keep, axis=None)[-keep:]
    i, j = np.unravel_index(top, T.shape)
    ri = np.clip(i[:, None] + _ring[:, 0], 0, T.shape[0] - 1)
    rj = np.clip(j[:, None] + _ring[:, 1], 0, T.shape[1] - 1)
    e = np.full(T.shape, -99.0)
    e[i, j] = np.minimum(new[i, j], T[i, j] - np.percentile(T[ri, rj], 90, axis=1))
    return e


def _aligned(a: Frame, b: Frame) -> bool:
    """The small fast scenes move about: compare only pictures of the same ground."""
    m = a.T.shape[0] // 2
    return a.T.shape == b.T.shape and abs(np.nan_to_num(a.lat[m, m]) - np.nan_to_num(b.lat[m, m])) < 0.02


def spots(vapour: list[Frame], heat: list[Frame], v_k: float = VAPOUR_K, h_k: float = HEAT_K, floor: bool = False) -> list[Plume]:
    """Plumes in one satellite's frames of one scene type, each judged against the two frames before it."""
    out = []
    for scene in sorted({f.scene for f in vapour}):
        fs = [f for f in vapour if f.scene == scene]
        hs = [f for f in heat if f.scene == scene]
        for n in range(1, len(fs)):
            f = fs[n]
            same = [p for p in fs[max(0, n - 2) : n] if _aligned(p, f)]
            h = [k for k in range(len(hs)) if abs((hs[k].t - f.t).total_seconds()) < 45 and _aligned(hs[k], f)]
            if not same or (f.t - same[-1].t).total_seconds() > 1300 or not h or h[0] == 0:
                continue
            hp = [p.T for p in hs[max(0, h[0] - 2) : h[0]] if _aligned(p, f)]
            if not hp:
                continue
            ev = excess(f.T, [p.T for p in same])
            eh = maximum_filter(excess(hs[h[0]].T, hp), 5)
            both = np.minimum(ev / v_k, eh / h_k)
            i, j = np.unravel_index(int(np.argmax(both)), both.shape)
            if (both[i, j] >= 1 or floor) and np.isfinite(f.lat[i, j]):
                out.append(
                    Plume(
                        f"{f.t:%Y-%m-%dT%H:%M:%SZ}",
                        round(float(f.lat[i, j]), 2),
                        round(float(f.lon[i, j]), 2),
                        f.sat,
                        scene,
                        round(float(ev[i, j]), 1),
                        round(float(eh[i, j]), 1),
                    )
                )
    return out


def believable(p: Plume) -> bool:
    """Close enough to its pad to be the launch, not weather at the edge of the crop."""
    return p.km_from_pad is not None and p.km_from_pad <= NEAR_KM


def km(a, b, c, d) -> float:
    p = math.radians
    h = math.sin(p(c - a) / 2) ** 2 + math.cos(p(a)) * math.cos(p(c)) * math.sin(p(d - b) / 2) ** 2
    return 12742 * math.asin(min(1, math.sqrt(h)))


def look(
    pad: str, a: datetime, b: datetime, reader: Reader | None = None, sats: Iterable[str] | None = None, floor: bool = False
) -> list[Plume]:
    """Search one launch site between two moments. Earlier frames are read too, to know what is new."""
    name, lat, lon, seen_by = PADS[pad]
    r = reader or Reader()
    out = []
    for sat in sats or seen_by:
        v, h = (r.frames(sat, band, lat, lon, a - timedelta(minutes=22), b) for band in ("vapour", "heat"))
        for p in spots(v, h, floor=floor):
            if p.t >= f"{a:%Y-%m-%dT%H:%M:%SZ}":
                p.pad, p.km_from_pad = name, round(km(lat, lon, p.lat, p.lon))
                out.append(p)
    return sorted(out, key=lambda p: p.t)
