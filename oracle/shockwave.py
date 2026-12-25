"""Shockwave: hear explosions with the world's public seismometers.

Thousands of research seismometers stream to open archives. A big blast shakes the ground hard
enough to be recorded hundreds of kilometres away, day or night, under cloud, whether or not
anyone reports it. Given a rough place and time this finds the stations around it, scans every
nearby point and moment for one whose wave would reach all of them on schedule, and reports when,
where and how strong, with the odds that noise alone would look as good.

What it cannot do: tell an explosion from a shallow earthquake or a quarry blast on its own, hear
small munitions (one shell is far too weak), or give an exact yield. It says so in every answer.
"""

from __future__ import annotations

import hashlib
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.optimize import least_squares
from scipy.signal import butter, sosfilt, sosfiltfilt

from .config import CACHE_DIR, USER_AGENT
from .http import log
from .mseed import Trace, read

UTC = timezone.utc
# Open FDSN archives, no key. A slow or missing one is skipped, never fatal.
CENTRES = {
    "earthscope": "https://service.earthscope.org",
    "geofon": "https://geofon.gfz.de",
    "orfeus": "https://www.orfeus-eu.org",
    "eth": "https://eida.ethz.ch",
    "resif": "https://ws.resif.fr",
    "bgr": "https://eida.bgr.de",
    "noa": "https://eida.gein.noa.gr",
    "koeri": "https://eida.koeri.boun.edu.tr",
    "niep": "https://eida-sc3.infp.ro",
    "uib": "https://eida.geo.uib.no",
    "ingv": "https://webservices.ingv.it",
    "ncedc": "https://service.ncedc.org",
    "scedc": "https://service.scedc.caltech.edu",
}
HZ = 4  # time step of the scan, per second
BAND = (2.0, 8.0)  # Hz: where regional blasts stand out from ocean noise
# IASP91 crust and upper mantle: thickness km, P km/s, S km/s
LAYERS = ((20.0, 5.8, 3.36), (15.0, 6.5, 3.75), (math.inf, 8.04, 4.47))
MIN_STATIONS = 4
HEARERS, LOUD = 6, 3.0  # for the hearing limit: this many stations at this many times their noise


def travel_s(km: np.ndarray | float, wave: str = "P") -> np.ndarray:
    """First arrival from a source at the surface through a layered crust."""
    d = np.asarray(km, float)
    v = [x[1 if wave == "P" else 2] for x in LAYERS]
    best = d / v[0]
    for k in range(1, len(v)):
        legs = [(h, vi) for (h, *_), vi in zip(LAYERS[:k], v[:k], strict=True)]
        wait = sum(2 * h * math.sqrt(1 / vi**2 - 1 / v[k] ** 2) for h, vi in legs)
        reach = sum(2 * h * vi / math.sqrt(v[k] ** 2 - vi**2) for h, vi in legs)
        best = np.where(d >= reach, np.minimum(best, d / v[k] + wait), best)
    return best


def dist_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    a1, o1, a2, o2 = (np.radians(np.asarray(x, float)) for x in (lat1, lon1, lat2, lon2))
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 12742.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def bearing(lat1, lon1, lat2, lon2) -> float:
    a1, a2, d = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    y, x = math.sin(d) * math.cos(a2), math.cos(a1) * math.sin(a2) - math.sin(a1) * math.cos(a2) * math.cos(d)
    return math.degrees(math.atan2(y, x)) % 360


@dataclass
class Station:
    centre: str
    net: str
    sta: str
    loc: str
    cha: str
    lat: float
    lon: float
    scale: float  # counts per m/s
    km: float = 0.0
    az: float = 0.0

    @property
    def key(self) -> str:
        return f"{self.net}.{self.sta}"


def _fetch(c: httpx.Client, method: str, url: str, **kw) -> bytes:
    """Archive data does not change once recorded, so keep it."""
    k = hashlib.sha1(f"{method}{url}{sorted(kw.get('params', {}).items())}{kw.get('content', '')}".encode()).hexdigest()
    f = CACHE_DIR / "seis" / k[:2] / k
    if f.exists():
        return f.read_bytes()
    r = c.request(method, url, **kw)
    if r.status_code in (204, 404):
        return b""
    r.raise_for_status()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(r.content)
    return r.content


def parse_stations(text: str, centre: str) -> list[Station]:
    out = []
    for line in text.splitlines():
        p = [x.strip() for x in line.split("|")]
        if line.startswith("#") or len(p) < 15:
            continue
        try:
            s = Station(centre, p[0], p[1], p[2].replace("--", ""), p[3], float(p[4]), float(p[5]), float(p[11] or 0))
        except ValueError:
            continue
        if p[13].upper() in ("M/S", ""):  # velocity sensors only
            out.append(s)
    return out


def stations(c: httpx.Client, lat: float, lon: float, t: datetime, radius_km: float, limit: int) -> tuple[list[Station], dict]:
    """Nearest stations, taken in turn from every direction: surrounding the source is what locates it."""
    q = {
        "latitude": round(lat, 3),
        "longitude": round(lon, 3),
        "maxradius": round(radius_km / 111.2, 3),
        "channel": "BHZ,HHZ",
        "level": "channel",
        "format": "text",
        "starttime": f"{t - timedelta(hours=1):%Y-%m-%dT%H:00:00}",
        "endtime": f"{t + timedelta(hours=2):%Y-%m-%dT%H:00:00}",
    }

    def ask(item: tuple[str, str]) -> tuple[str, list[Station], str]:
        name, base = item
        try:
            return (
                name,
                parse_stations(_fetch(c, "GET", f"{base}/fdsnws/station/1/query", params=q).decode("utf-8", "replace"), name),
                "",
            )
        except httpx.HTTPError as e:
            return name, [], type(e).__name__

    best: dict[str, Station] = {}
    note = {}
    with ThreadPoolExecutor(len(CENTRES)) as ex:
        for name, got, err in ex.map(ask, CENTRES.items()):
            note[name] = err or len({s.key for s in got})
            for s in got:
                old = best.get(s.key)
                # 20-40 Hz channels carry all we need at a fifth of the download
                if old is None or (old.centre == s.centre and (s.cha, s.loc) < (old.cha, old.loc)):
                    s.km, s.az = float(dist_km(lat, lon, s.lat, s.lon)), bearing(lat, lon, s.lat, s.lon)
                    best[s.key] = s
    sectors: list[list[Station]] = [[] for _ in range(8)]
    for s in sorted(best.values(), key=lambda s: s.km):
        sectors[int(s.az // 45) % 8].append(s)
    pick: list[Station] = []
    while len(pick) < limit and any(sectors):
        for k in sectors:
            if k and len(pick) < limit:
                pick.append(k.pop(0))
    return pick, note


def waveforms(c: httpx.Client, sts: list[Station], a: datetime, b: datetime) -> tuple[dict[str, Trace], int]:
    groups: dict[str, list[Station]] = {}
    for s in sts:
        groups.setdefault(s.centre, []).append(s)
    jobs = [(k, v[i : i + 8]) for k, v in groups.items() for i in range(0, len(v), 8)]

    def ask(job) -> bytes:
        centre, some = job
        body = "".join(f"{s.net} {s.sta} {s.loc or '--'} {s.cha} {a:%Y-%m-%dT%H:%M:%S} {b:%Y-%m-%dT%H:%M:%S}\n" for s in some)
        try:
            return _fetch(c, "POST", f"{CENTRES[centre]}/fdsnws/dataselect/1/query", content=body)
        except httpx.HTTPError:
            return b""

    out: dict[str, Trace] = {}
    bad = 0
    with ThreadPoolExecutor(6) as ex:
        for buf in ex.map(ask, jobs):
            got, n = read(buf)
            bad += n
            for tr in got:
                k = ".".join(tr.id.split(".")[:2])
                if k not in out or len(tr.data) > len(out[k].data):
                    out[k] = tr
    return out, bad


def onset(tr: Trace, t0: float, n: int) -> tuple[np.ndarray, float] | None:
    """How suddenly the shaking grows at each step, 0 (steady) to 1 (8x or more in a second)."""
    x = tr.data
    ok = np.isfinite(x)
    if tr.rate < 2.2 * BAND[1] or ok.sum() < 60 * tr.rate or ok.mean() < 0.7:
        return None
    x = np.where(ok, x, np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok]))
    sos = butter(3, BAND, "band", fs=tr.rate, output="sos")
    e = np.abs(sosfiltfilt(sos, x - x.mean()))
    if not np.any(e > 0):
        return None
    idx = np.floor((tr.start - t0 + np.arange(len(e)) / tr.rate) * HZ).astype(int)
    sel = (idx >= 0) & (idx < n) & ok
    p, m = np.zeros(n), np.zeros(n)
    np.add.at(p, idx[sel], e[sel] ** 2)
    np.add.at(m, idx[sel], 1)
    have = m > 0
    if have.sum() < 60 * HZ:
        return None
    p = np.where(have, p / np.maximum(m, 1), np.median(p[have] / m[have]))
    sta = uniform_filter1d(p, HZ, origin=-(HZ // 2))  # the second ahead
    lead = 20 * HZ
    cs = np.concatenate([[0], np.cumsum(p)])
    i = np.arange(n)
    lo = np.maximum(i - lead, 0)
    lta = (cs[i] - cs[lo]) / np.maximum(i - lo, 1)
    floor = np.percentile(p, 5)
    r = 0.5 * np.log2(np.maximum(sta, 1e-30) / np.maximum(lta, max(floor, 1e-30)))
    r[:lead] = 0
    near = maximum_filter1d((~have).astype(np.uint8), 2 * HZ + 1) > 0
    r[near] = 0  # the edge of a gap is not an arrival
    return np.clip(r / 3, 0, 1).astype(np.float32), float(np.sqrt(np.median(p[have])))


def pick(tr: Trace, about: float, before: float = 6.0, after: float = 1.5) -> float:
    """Exact arrival: the split that best divides steady noise from new signal (Maeda's AIC)."""
    a = int((about - before - 8 - tr.start) * tr.rate)
    b = int((about + after - tr.start) * tr.rate)
    if a < 0 or b > len(tr.data) or not np.isfinite(tr.data[a:b]).all():
        return about
    x = tr.data[a:b] - tr.data[a:b].mean()
    # causal filter: a zero-phase one would smear the arrival backwards in time
    y = sosfilt(butter(2, BAND, "band", fs=tr.rate, output="sos"), x)[int(4 * tr.rate) :]
    n = len(y)
    c = np.cumsum(y**2)
    k = np.arange(int(tr.rate), n - int(0.4 * tr.rate))
    if len(k) < 5 or c[-1] <= 0:
        return about
    aic = k * np.log(np.maximum(c[k] / k, 1e-30)) + (n - k) * np.log(np.maximum((c[-1] - c[k]) / (n - k), 1e-30))
    return tr.start + (a + int(4 * tr.rate) + int(k[aic.argmin()])) / tr.rate


@dataclass
class Heard:
    found: bool
    time: datetime | None = None
    lat: float = 0.0
    lon: float = 0.0
    error_km: float = 0.0  # 90% of re-fits land inside this
    magnitude: float | None = None
    mag_spread: float | None = None
    chance: float = 1.0  # odds that noise in a window this long looks this good
    score: float = 0.0
    heard_by: list[dict] = field(default_factory=list)
    listened: int = 0
    gap_deg: float = 360.0  # widest direction with no station that heard it
    offset_km: float | None = None  # from the place asked about
    air: dict | None = None  # what microphone arrays heard of it, where any are in reach
    limit: float | None = None  # magnitude that should have been heard here at the time
    note: str = ""
    listed: dict | None = None  # the same event in an analyst's catalogue
    centres: dict = field(default_factory=dict)
    window: tuple[str, str] = ("", "")

    def sentence(self) -> str:
        if not self.found:
            return self.note
        size = f"magnitude {self.magnitude}" if self.magnitude is not None else "size unclear"
        t = (
            f"Ground shock at {self.time:%Y-%m-%d %H:%M:%S} UTC near {self.lat:.2f}, {self.lon:.2f} "
            f"(likely within {self.error_km:.0f} km), {size}, felt by {len(self.heard_by)} of {self.listened} stations."
        )
        if self.gap_deg > 200:
            t += " The stations all lie to one side, so the place could be further off than that."
        e = self.listed
        if e:
            what = "" if e["kind"] == "not stated" else f" as {e['kind']}"
            t += f" {e['by']} lists it{what}, magnitude {e['magnitude']}, {e['km']:.0f} km from this fix."
        else:
            t += " Neither USGS nor EMSC lists it."
        return f"{t} Explosions, quarry blasts and shallow earthquakes can look alike from this alone."

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["text"] = self.sentence()
        d["time"] = self.time.isoformat(timespec="seconds") if self.time else None
        for k, n in (("lat", 3), ("lon", 3), ("error_km", 1), ("score", 3), ("gap_deg", 0)):
            d[k] = round(d[k], n)
        return d


class Scan:
    """Every point on a grid, every quarter second: would one source explain all the stations?"""

    def __init__(self, sts: list[Station], cf: np.ndarray, t0: float, search: tuple[int, int]) -> None:
        self.sts, self.cf, self.t0 = sts, cf, t0
        self.a, self.b = search  # scan origin times in this index range
        self.lat, self.lon = np.array([s.lat for s in sts]), np.array([s.lon for s in sts])

    def grid(self, lat: float, lon: float, half_km: float, step_km: float) -> tuple[np.ndarray, np.ndarray]:
        k = np.arange(-half_km, half_km + step_km / 2, step_km)
        y, x = np.meshgrid(k, k, indexing="ij")
        keep = np.hypot(x, y) <= half_km * 1.001
        return lat + y[keep] / 111.2, lon + x[keep] / (111.2 * max(math.cos(math.radians(lat)), 0.05))

    def widen(self, cf: np.ndarray, step_km: float) -> tuple[np.ndarray, np.ndarray]:
        slack = lambda v: 2 * int(round((0.4 + 0.5 * step_km / v) * HZ)) + 1
        return maximum_filter1d(cf, slack(6.0), axis=1), maximum_filter1d(cf, slack(3.5), axis=1)

    def run(self, glat: np.ndarray, glon: np.ndarray, cf: np.ndarray, step_km: float) -> tuple[float, int, int]:
        """Best (score, node, time index)."""
        p, s = self.widen(cf, step_km)
        d = dist_km(glat[:, None], glon[:, None], self.lat[None], self.lon[None])
        tp, ts = (np.round(travel_s(d, w) * HZ).astype(int) for w in "PS")
        n = self.b - self.a
        best = (-1.0, 0, 0)
        # near stations hear a blast first and loudest; far ones may rightly hear nothing
        w = np.exp(-d / 350.0)
        w /= w.sum(1, keepdims=True)
        for g in range(len(glat)):
            sm = np.zeros(n, np.float32)
            for j in range(len(self.sts)):
                a = self.a + tp[g, j]
                b = self.a + ts[g, j]
                sm += np.float32(w[g, j]) * (p[j, a : a + n] + 0.5 * s[j, b : b + n])
            k = int(sm.argmax())
            if sm[k] > best[0]:
                best = (float(sm[k]), g, k)
        return best[0] / 1.5, best[1], best[2]


def chance_of(score: float, null: np.ndarray) -> float:
    """Tail odds from a Gumbel fit to the best score of scrambled recordings."""
    beta = max(float(null.std(ddof=1)) * math.sqrt(6) / math.pi, 1e-4)
    mu = float(null.mean()) - 0.5772 * beta
    return float(-math.expm1(-math.exp(min(-(score - mu) / beta, 50))))


def _wood_anderson(tr: Trace, scale: float, a: int, b: int) -> np.ndarray:
    """The stretch as a classic Wood-Anderson instrument would have drawn it, in mm."""
    x = (tr.data[a:b] - tr.data[a:b].mean()) / scale
    f = np.fft.rfftfreq(len(x), 1 / tr.rate)
    s = 2j * np.pi * f
    w0 = 2 * np.pi * 1.25
    wa = np.zeros(len(f), complex)
    wa[1:] = 2080 * s[1:] / (s[1:] ** 2 + 2 * 0.7 * w0 * s[1:] + w0**2)  # velocity in, trace displacement out
    wa *= 1 / (1 + (1.0 / np.maximum(f, 1e-6)) ** 6)  # drop swell below 1 Hz
    return np.abs(np.fft.irfft(np.fft.rfft(x * np.hanning(len(x)) ** 0.05) * wa, len(x))) * 1000


def _distance_term(km: float) -> float:
    r = max(km, 10.0)
    return 1.11 * math.log10(r / 100) + 0.00189 * (r - 100) + 3.0  # Hutton and Boore, 1987


def magnitude(tr: Trace, st: Station, t0: float, km: float) -> float | None:
    """Local (Richter) magnitude at one station."""
    if st.scale <= 0 or km > 700:
        return None
    a = int((t0 + float(travel_s(km)) - 2 - tr.start) * tr.rate)
    b = int((t0 + float(travel_s(km, "S")) + 30 + km / 20 - tr.start) * tr.rate)
    lead = int(40 * tr.rate)
    if a - lead < 0 or b > len(tr.data) or not np.isfinite(tr.data[a - lead : b]).all():
        return None
    y = _wood_anderson(tr, st.scale, a - lead, b)
    sig, noise = y[lead:].max(), y[int(5 * tr.rate) : lead - int(2 * tr.rate)].max()
    return math.log10(sig) + _distance_term(km) if sig >= 2 * noise else None


def hearing_limit(sts: list[Station], traces: dict[str, Trace], lat: float, lon: float) -> float | None:
    """The smallest magnitude that should have stood out here, from how noisy each station was at the time."""
    need = []
    for s in sts:
        tr = traces.get(s.key)
        km = float(dist_km(lat, lon, s.lat, s.lon))
        if tr is None or s.scale <= 0 or km > 700:
            continue
        w = int(30 * tr.rate)
        starts = range(0, len(tr.data) - w, max((len(tr.data) - w) // 12, 1))
        peaks = [
            float(_wood_anderson(tr, s.scale, i, i + w)[w // 6 : -w // 6].max())
            for i in starts
            if np.isfinite(tr.data[i : i + w]).all()
        ]
        if peaks and np.median(peaks) > 0:
            need.append(math.log10(LOUD * float(np.median(peaks))) + _distance_term(km))
    return round(sorted(need)[HEARERS - 1], 1) if len(need) >= HEARERS else None


def _fit(sts, tp, ts, start) -> tuple[float, float, float]:
    """Least-squares place and time from picked arrivals, forgiving of a few bad ones."""
    la, lo = np.array([s.lat for s in sts]), np.array([s.lon for s in sts])
    c = 111.2 * math.cos(math.radians(start[0]))

    def res(v):
        d = dist_km(start[0] + v[0] / 111.2, start[1] + v[1] / c, la, lo)
        a, b = (tp - v[2] - travel_s(d)) / 0.5, (ts - v[2] - travel_s(d, "S")) / 1.5
        return np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)], [v[0] / 200, v[1] / 200]])

    v = least_squares(res, [0, 0, start[2]], loss="soft_l1", x_scale=[5, 5, 1]).x
    return start[0] + v[0] / 111.2, start[1] + v[1] / c, float(v[2])


CATALOGUES = {
    "USGS": "https://earthquake.usgs.gov/fdsnws/event/1/query",
    "EMSC": "https://www.seismicportal.eu/fdsnws/event/1/query",
}


def catalogued(c: httpx.Client, h: Heard) -> dict | None:
    """What analysts at USGS or EMSC called it, if they list it. Also catches a big quake elsewhere rattling everyone."""
    near = []
    for name, url in CATALOGUES.items():
        q = {
            "format": "text",
            "starttime": f"{h.time - timedelta(seconds=30):%Y-%m-%dT%H:%M:%S}",
            "endtime": f"{h.time + timedelta(seconds=30):%Y-%m-%dT%H:%M:%S}",
            "latitude": round(h.lat, 2),
            "longitude": round(h.lon, 2),
            "maxradius": 1.5,
        }
        try:
            rows = _fetch(c, "GET", url, params=q).decode("utf-8", "replace").splitlines()
        except httpx.HTTPError:
            continue
        for r in rows:
            p = r.split("|")
            if r.startswith("#") or len(p) < 13:
                continue
            km = float(dist_km(h.lat, h.lon, float(p[2]), float(p[3])))
            near.append(
                {
                    "by": name,
                    "time": p[1][:19] + "Z",
                    "km": round(km, 1),
                    "magnitude": float(p[10] or 0),
                    "kind": (p[13] if len(p) > 13 else "").strip().lower() or "not stated",
                    "place": p[12].strip(),
                }
            )
    return min(near, key=lambda e: e["km"], default=None)


def analyse(
    sts: list[Station],
    traces: dict[str, Trace],
    lat: float,
    lon: float,
    a: datetime,
    b: datetime,
    search_km: float = 60.0,
    shuffles: int = 24,
    alarm: float = 1e-4,
    seed: int = 0,
) -> Heard:
    far = max((s.km for s in sts), default=0) + search_km * 1.5
    lead, tail = 45, float(travel_s(far, "S")) + 10
    t0 = a.timestamp() - lead
    span = (b - a).total_seconds()
    n = int((lead + span + tail) * HZ) + 2 * HZ
    use, rows = [], []
    for s in sts:
        got = onset(traces[s.key], t0, n) if s.key in traces else None
        if got:
            use.append(s)
            rows.append(got[0])
    out = Heard(False, listened=len(use), window=(a.isoformat(timespec="seconds"), b.isoformat(timespec="seconds")))
    if len(use) < MIN_STATIONS:
        out.note = f"Only {len(use)} usable open stations nearby: too few to listen."
        return out
    out.limit = hearing_limit(use, traces, lat, lon)
    cf = np.stack(rows)
    scan = Scan(use, cf, t0, (lead * HZ, lead * HZ + max(int(span * HZ), 1)))
    step = max(search_km / 6, 5.0)
    glat, glon = scan.grid(lat, lon, search_km, step)
    top, g, k = scan.run(glat, glon, cf, step)
    # The same recordings, slid against each other: real noise, no common source.
    rng = np.random.default_rng(seed)
    null = np.array(
        [scan.run(glat, glon, np.stack([np.roll(r, int(rng.integers(n))) for r in cf]), step)[0] for _ in range(shuffles)]
    )
    out.score, out.chance = top, chance_of(top, null)
    la, lo = float(glat[g]), float(glon[g])
    for half, st in ((step * 1.5, step / 3), (step / 2, step / 10)):
        fa, fo = scan.grid(la, lo, half, st)
        _, g, k = scan.run(fa, fo, cf, st)
        la, lo = float(fa[g]), float(fo[g])
    origin = t0 + (scan.a + k) / HZ

    d = dist_km(la, lo, scan.lat, scan.lon)
    tp, ts = np.full(len(use), np.nan), np.full(len(use), np.nan)
    for j in range(len(use)):
        for wave, arr, tol in (("P", tp, 1.5 + d[j] * 0.006), ("S", ts, 2.0 + d[j] * 0.012)):
            mid = int((origin - t0 + float(travel_s(d[j], wave))) * HZ)
            i, w = max(mid - int(tol * HZ), 0), int(2 * tol * HZ) + 1
            seg = cf[j, i : i + w]
            if len(seg) and seg.max() > 0.33:  # grew at least twofold within a second
                about = t0 + (i + int(seg.argmax())) / HZ
                arr[j] = pick(traces[use[j].key], about) if wave == "P" else about
    hit = np.isfinite(tp) | np.isfinite(ts)
    out.heard_by = [
        {
            "station": s.key,
            "km": round(float(x)),
            "lat": round(s.lat, 3),
            "lon": round(s.lon, 3),
            "p": bool(np.isfinite(p)),
            "s": bool(np.isfinite(q)),
        }
        for s, x, p, q, h in sorted(zip(use, d, tp, ts, hit, strict=True), key=lambda r: r[1])
        if h
    ]
    if hit.sum() < MIN_STATIONS or out.chance > alarm:
        out.note = "Nothing stood out from the background shaking. " + (
            f"A blast above about magnitude {out.limit} should have; a smaller one could have gone unheard."
            if out.limit is not None
            else "A smaller blast could still have happened."
        )
        return out
    hs = [s for s, h in zip(use, hit, strict=True) if h]
    hp, hq = tp[hit], ts[hit]
    la, lo, origin = _fit(hs, hp, hq, (la, lo, origin))
    boots = []
    for _ in range(40):  # leave some stations out, see how far the answer moves
        i = rng.integers(0, len(hs), len(hs))
        if len(set(i.tolist())) >= 3:
            boots.append(_fit([hs[q] for q in i], hp[i], hq[i], (la, lo, origin))[:2])
    off = [float(dist_km(la, lo, *q)) for q in boots]
    out.found, out.lat, out.lon = True, la, lo
    out.time = datetime.fromtimestamp(origin, UTC)
    # 8 km for what the simple Earth model gets wrong. Picked on two US test sets, where 96% and 92% then fell inside
    out.error_km = math.hypot(float(np.percentile(off, 90)), 8.0) if off else 99.0
    out.offset_km = round(float(dist_km(lat, lon, la, lo)), 1)
    az = sorted(bearing(la, lo, s.lat, s.lon) for s in hs)
    out.gap_deg = max((q - p) % 360 or 360 for p, q in zip(az, az[1:] + az[:1], strict=True))
    m = [magnitude(traces[s.key], s, origin, float(dist_km(la, lo, s.lat, s.lon))) for s in hs]
    m = [q for q in m if q is not None]
    if len(m) >= 3:
        out.magnitude = round(float(np.median(m)), 1)
        out.mag_spread = round(float(np.median(np.abs(np.array(m) - np.median(m))) * 1.48), 1)
    return out


def listen(
    lat: float, lon: float, t: datetime, minutes: float = 10, search_km: float = 60, radius_km: float = 500, limit: int = 32, **kw
) -> Heard:
    """Did the ground jump near here, within `minutes` either side of `t`?"""
    a, b = t - timedelta(minutes=minutes), t + timedelta(minutes=minutes)
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=40, follow_redirects=True) as c:
        sts, note = stations(c, lat, lon, t, radius_km, limit)
        tr, bad = waveforms(
            c, sts, a - timedelta(seconds=60), b + timedelta(seconds=float(travel_s(radius_km + search_km, "S")) + 60)
        )
        h = analyse(sts, tr, lat, lon, a, b, search_km, **kw)
        if h.found:
            h.listed = catalogued(c, h)
            try:
                from .ear import confirm  # it borrows this module's geometry

                h.air = confirm(h.lat, h.lon, h.time, 1, wait_s=20)  # a slow archive must not hold up the answer
            except Exception as exc:  # noqa: BLE001 - a second opinion, never essential
                log(f"  second ear: {type(exc).__name__}: {exc}")
    h.centres = {**note, "bad_records": bad}
    return h
