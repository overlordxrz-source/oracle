"""Second Ear: explosions heard through the air, hundreds of kilometres away.

A large blast makes sound too low to hear. In the right winds it is carried 50 km up and comes back
down far away. A cluster of microphones a few hundred metres apart feels the wave arrive in a certain
order, which gives the direction it came from. Three such clusters near Eastern Europe share their
recordings openly, minutes after the fact: Plostina (Romania), Piszkesteto (Hungary) and I26 (Germany).

Shockwave hears the ground; this hears the air. A real surface blast should do both, an earthquake
should not, so the two together say more than either.

Honest limits: the upper winds decide everything. They blow westward in summer, which favours these
stations, and the other way in winter. Ocean waves, aircraft and industry sound all day, so a match only
counts against how often the same direction sounds anyway. Bearings are good to a few degrees.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .config import USER_AGENT
from .mseed import read as read_mseed
from .shockwave import bearing, dist_km

RATE = 20.0  # samples a second, after thinning
BAND = (0.6, 4.0)  # Hz
WIN_S, HOP_S = 20.0, 10.0
SPEEDS = np.array([0.31, 0.33, 0.35, 0.37, 0.40, 0.44])  # km/s across the ground: sound, not shaking
AZ = np.arange(0, 360, 3.0)
CELERITY = (0.24, 0.345)  # km/s, distance over travel time for blasts heard far away
AIM = 7.0  # degrees either side of the true bearing: wind bends the path
FLOOR = 0.03
NEAR, FAR = 100, 2200  # km
LIKENESS = 0.5  # how alike the microphones must be, 0 to 1; fitted on quiet nights

ARRAYS = {
    "plostina": ("Plostina, Romania", "https://eida-sc3.infp.ro", "RO", "BDF", {"IPH1": (45.852, 26.6466), "IPH2": (45.8502, 26.6437), "IPH3": (45.854, 26.6455), "IPH4": (45.8512, 26.6498)}),  # noqa: E501
    "piszkesteto": ("Piszkesteto, Hungary", "https://geofon.gfz.de", "HN", "BDF", {"PSZI1": (47.91794, 19.89352), "PSZI2": (47.91649, 19.89582), "PSZI3": (47.91665, 19.89306), "PSZI4": (47.91831, 19.89078)}),  # noqa: E501
    "bavaria": ("Bavarian Forest, Germany", "https://eida.bgr.de", "GR", "BDF", {"I26H1": (48.846135, 13.71793), "I26H4": (48.838572, 13.715775), "I26H5": (48.844298, 13.701987), "I26H6": (48.847854, 13.710707), "I26H7": (48.846178, 13.713941), "I26H8": (48.844365, 13.712018)}),  # noqa: E501
}  # fmt: skip


def place(array: str) -> tuple[float, float]:
    p = np.array(list(ARRAYS[array][4].values()))
    return float(p[:, 0].mean()), float(p[:, 1].mean())


@dataclass
class Heard:
    array: str
    lat: float
    lon: float
    km: float
    bearing: float  # where the sound should come from
    window: tuple[str, str]
    heard_s: float  # seconds of matching sound in the arrival window
    usual_s: float  # the same for windows of equal length earlier and later
    p: float  # share of comparable windows with as much or more
    arrival: str | None
    from_deg: float | None
    likeness: float | None

    def dict(self) -> dict:
        return asdict(self)


def fetch(array: str, a: datetime, b: datetime, c: httpx.Client | None = None, wait_s: float = 60) -> tuple[float, np.ndarray, np.ndarray]:  # noqa: E501
    """(start in unix seconds, microphones x samples at RATE, positions in km east/north)."""
    _, host, net, cha, mics = ARRAYS[array]
    c = c or httpx.Client(timeout=60, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    q = {
        "network": net,
        "station": ",".join(mics),
        "channel": cha,
        "starttime": f"{a:%Y-%m-%dT%H:%M:%S}",
        "endtime": f"{b:%Y-%m-%dT%H:%M:%S}",
    }
    end, raw = time.monotonic() + wait_s, bytearray()
    with c.stream("GET", f"{host}/fdsnws/dataselect/1/query", params=q, timeout=wait_s) as r:
        r.raise_for_status()
        for part in r.iter_bytes():
            raw += part
            if time.monotonic() > end:  # a trickle would never trip the ordinary timeout
                raise httpx.ReadTimeout("too slow")
    t0, n = a.timestamp(), int((b - a).total_seconds() * RATE)
    la0, lo0 = place(array)
    rows, xy = [], []
    for tr in read_mseed(bytes(raw))[0] if r.status_code == 200 else []:
        sta = tr.id.split(".")[1]
        x = np.asarray(tr.data, float)
        ok = np.isfinite(x)
        if sta not in mics or ok.mean() < 0.9 or len(x) < 60 * tr.rate:
            continue
        x = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
        sos = butter(3, BAND, "band", fs=tr.rate, output="sos")
        x = sosfiltfilt(sos, x - x.mean())
        rows.append(np.interp(t0 + np.arange(n) / RATE, tr.start + np.arange(len(x)) / tr.rate, x, left=0, right=0))
        la, lo = mics[sta]
        xy.append(((lo - lo0) * 111.32 * math.cos(math.radians(la0)), (la - la0) * 110.57))
    return t0, np.array(rows).reshape(-1, n), np.array(xy).reshape(-1, 2)


def beams(x: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each window: how alike the microphones are when lined up on the best direction, and that direction."""
    m, n = x.shape
    w, h = int(WIN_S * RATE), int(HOP_S * RATE)
    starts = np.arange(0, n - w + 1, h)
    if m < 3 or not len(starts):
        return np.zeros(0), np.zeros(0)
    pi, pj = np.triu_indices(m, 1)
    # A wave from azimuth z moves towards z+180: a microphone further along z hears it earlier.
    u = np.column_stack([np.sin(np.radians(AZ)), np.cos(np.radians(AZ))])
    d = -(xy @ u.T)[:, :, None] / SPEEDS  # delay of each mic, s: mics x az x speed
    lag = (d[pj] - d[pi]).reshape(len(pi), -1) * RATE
    size, up = 1024, 4
    k = np.round(lag * up).astype(int) % (size * up)
    like, az = np.zeros(len(starts)), np.zeros(len(starts))
    taper = np.hanning(w)
    for s0 in range(0, len(starts), 64):
        seg = np.stack([x[:, s : s + w] for s in starts[s0 : s0 + 64]])
        seg = (seg - seg.mean(-1, keepdims=True)) * taper
        e = np.sqrt((seg**2).sum(-1, keepdims=True))
        f = np.fft.rfft(seg / np.maximum(e, 1e-12), size)
        cc = np.fft.irfft(f[:, pj] * np.conj(f[:, pi]), size * up) * up
        v = np.stack([cc[:, p, k[p]] for p in range(len(pi))]).mean(0)
        best = v.argmax(1)
        like[s0 : s0 + 64], az[s0 : s0 + 64] = v.max(1), AZ[best // len(SPEEDS)]
        like[s0 : s0 + 64][(e[..., 0] < 1e-9).any(1)] = 0  # a gap, not a sound
    return like, az


def off(a: np.ndarray | float, b: float) -> np.ndarray:
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def hear(
    array: str, lat: float, lon: float, t: datetime, slack_min: float = 3, around_h: float = 4,
    c: httpx.Client | None = None, wait_s: float = 60
) -> Heard | None:
    """Did this array hear sound from that place, in the time sound needs, more than it usually does from there?

    `slack_min` widens the window when the event time is only roughly known."""
    la, lo = place(array)
    km = float(dist_km(la, lo, lat, lon))
    if not NEAR < km < FAR:
        return None
    first = t + timedelta(seconds=km / CELERITY[1] - slack_min * 60)
    last = t + timedelta(seconds=km / CELERITY[0] + slack_min * 60)
    a, b = first - timedelta(hours=around_h), min(last + timedelta(hours=around_h), datetime.now(timezone.utc))
    if b < last:
        return None  # the sound may still be on its way
    try:
        t0, x, xy = fetch(array, a, b, c, wait_s)
    except (httpx.HTTPError, ValueError):
        return None
    like, az = beams(x, xy)
    if len(like) < 100:
        return None
    to = bearing(la, lo, lat, lon)
    hit = (like >= LIKENESS) & (off(az, to) <= AIM)
    at = t0 + np.arange(len(like)) * HOP_S
    inside = (at >= first.timestamp()) & (at <= last.timestamp())
    n = int(inside.sum())
    heard = int(hit[inside].sum())
    run = np.convolve(hit & ~inside, np.ones(n), "valid")  # every other window of the same length
    clean = np.convolve(inside, np.ones(n), "valid") == 0
    ref = run[clean]
    k = np.flatnonzero(hit & inside)
    top = int(k[np.argmax(like[k])]) if len(k) else None
    iso = lambda d: f"{d:%Y-%m-%dT%H:%M:%SZ}"  # noqa: E731
    return Heard(
        ARRAYS[array][0], round(la, 3), round(lo, 3), round(km), round(to, 1), (iso(first), iso(last)), heard * HOP_S,
        round(float(ref.mean()) * HOP_S, 1) if len(ref) else 0.0,
        round(float(((ref >= heard).sum() + 1) / (len(ref) + 1)), 4) if heard and len(ref) else 1.0,
        iso(datetime.fromtimestamp(at[top], timezone.utc)) if top is not None else None,
        float(az[top]) if top is not None else None, round(float(like[top]), 2) if top is not None else None,
    )  # fmt: skip


def confirm(
    lat: float, lon: float, t: datetime, slack_min: float = 3, c: httpx.Client | None = None, wait_s: float = 60
) -> dict:
    """Ask every array in reach about one event."""
    with ThreadPoolExecutor(3) as ex:
        got = [h for h in ex.map(lambda k: hear(k, lat, lon, t, slack_min, c=c, wait_s=wait_s), ARRAYS) if h]
    reach = sum(NEAR < float(dist_km(*place(k), lat, lon)) < FAR for k in ARRAYS)
    best = min((h.p for h in got), default=1.0)
    # Several arrays, several chances to be lucky. And on ordinary days up to 3 in 100 random places score "1 in 500",
    # because real sounds come and go, so nothing better than 3% is ever claimed.
    p = max(FLOOR, min(1.0, best * max(1, len(got))))
    return {
        "heard": p < 0.05,
        "p": round(p, 4),
        "arrays": [h.dict() for h in got],
        "note": ""
        if len(got) == reach and got
        else "No open infrasound array in reach."
        if not reach
        else f"{reach - len(got)} of {reach} arrays in reach gave no data in time.",
    }
