"""Radar Weather: how much radio noise a whole region throws at a passing radar satellite.

ESA's Sentinel-1 listens at 5.4 GHz between its own pulses. Strong ground transmitters near that
frequency (air-defence and naval radars, some weather radars, jammers) spoil that silence, and since late
2021 ESA ships a small report with every picture saying so. Oracle reads only those reports, never the
picture, and counts: of all the listening moments over a region, what share was spoiled?

This is kept at the size of a region on purpose. The code refuses boxes under 3 degrees and never
returns where inside the box the noise was, so it says "the Gulf is louder than usual", never "a radar is here".

Honest limits: weather radars and civil links count too; a quiet region may just have its radars
switched off as the satellite passes, whose times are public.
"""

from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone

import httpx
import numpy as np

from .config import CACHE_DIR, USER_AGENT

PC = "https://planetarycomputer.microsoft.com/api"
MIN_DEG = 3.0
WINDOW = 12  # days: one full repeat of the satellite's ground tracks
FIRST = date(2021, 11, 20)  # ESA's reports start here

# lon/lat boxes, west south east north
REGIONS: dict[str, tuple[str, tuple[float, float, float, float]]] = {
    "ukraine-east": ("Eastern Ukraine", (34, 46.5, 39, 50)),
    "ukraine-west": ("Western Ukraine", (23, 48, 28, 51)),
    "crimea": ("Crimea and the northern Black Sea", (31, 43.5, 37, 46.5)),
    "belarus": ("Belarus", (24, 52, 31, 55.5)),
    "kaliningrad": ("Kaliningrad and the southern Baltic", (18, 53.5, 23, 56.5)),
    "israel-lebanon": ("Israel and Lebanon", (33.5, 30, 36.5, 34)),
    "syria": ("Syria", (36.5, 33, 41.5, 37)),
    "iran-west": ("Western Iran", (46, 31, 52, 36)),
    "gulf": ("The southern Gulf", (49, 24, 54, 28)),
    "hormuz": ("Strait of Hormuz", (54, 25, 58, 28.5)),
    "red-sea": ("Yemen and the southern Red Sea", (41, 12, 46, 17)),
    "north-korea": ("North Korea", (125, 38, 130, 41.5)),
    "taiwan": ("Taiwan and the strait", (118, 22, 122.5, 26)),
    "kashmir": ("Northern India and Pakistan", (72, 31, 77, 35.5)),
    "sahara": ("Algerian Sahara (quiet control)", (0, 24, 6, 30)),
    "amazon": ("Amazon (quiet control)", (-65, -8, -58, -2)),
}
CONTROLS = ("sahara", "amazon")


@dataclass
class Reading:
    region: str
    a: str
    z: str
    pictures: int
    moments: int
    spoiled: int
    share: float
    low: float
    high: float

    def dict(self) -> dict:
        return asdict(self)


def check_box(box: tuple[float, float, float, float]) -> None:
    if box[2] - box[0] < MIN_DEG or box[3] - box[1] < MIN_DEG:
        raise ValueError(f"Radar Weather only reads whole regions: at least {MIN_DEG:.0f} by {MIN_DEG:.0f} degrees")


def client() -> httpx.Client:
    return httpx.Client(timeout=40, headers={"User-Agent": USER_AGENT}, limits=httpx.Limits(max_connections=24))


def parse(xml: str) -> tuple[int, int]:
    """(listening moments, spoiled moments) in one report."""
    return xml.count("<rfiDetectionFromNoiseReport>"), len(re.findall(r"<rfiDetected>\s*true", xml))


def _pictures(c: httpx.Client, box, a: date, z: date) -> list[str]:
    q = {
        "collections": ["sentinel-1-grd"],
        "bbox": list(box),
        "datetime": f"{a}T00:00:00Z/{z}T00:00:00Z",
        "limit": 250,
        "fields": {"include": ["id", "assets.vv", "assets.hh"]},
    }
    r = c.post(f"{PC}/stac/v1/search", json=q)
    r.raise_for_status()
    out = {}
    for f in r.json()["features"]:
        h = (f["assets"].get("vv") or f["assets"].get("hh") or {}).get("href", "")
        if "_IW_GRDH_" in f["id"] and h:
            out[f["id"][:62]] = h.split("/measurement/")[0] + ("" if "vv" in f["assets"] else "#hh")
    return sorted(out.values())


def read(region: str, a: date, z: date, c: httpx.Client | None = None, box=None, workers: int = 8) -> Reading:
    """The share of spoiled moments over a region between two dates, with a 95% range over pictures."""
    name, b = REGIONS[region] if box is None else (region, box)
    check_box(b)
    keep = CACHE_DIR / "radarweather" / f"{region}_{a}_{z}.json"
    if box is None and keep.exists():
        return Reading(**json.loads(keep.read_text()))
    c = c or client()
    r = c.get(f"{PC}/sas/v1/token/sentinel-1-grd")
    r.raise_for_status()
    tok = r.json()["token"]

    def one(p: str) -> tuple[int, int] | None:
        base, _, hh = p.partition("#")
        try:
            r = c.get(f"{base}/annotation/rfi/rfi-iw-{'hh' if hh else 'vv'}.xml?{tok}")
        except httpx.HTTPError:
            return None
        return parse(r.text) if r.status_code == 200 else None

    with ThreadPoolExecutor(workers) as ex:
        got = np.array([g for g in ex.map(one, _pictures(c, b, a, z)) if g and g[0]], float).reshape(-1, 2)
    n, k = got.sum(0) if len(got) else (0, 0)
    lo = hi = share = float("nan")
    if n:
        share = k / n
        s = np.random.default_rng(0).integers(0, len(got), (1000, len(got)))
        t = got[s].sum(1)
        lo, hi = np.percentile(t[:, 1] / t[:, 0], [2.5, 97.5])
    out = Reading(name, str(a), str(z), len(got), int(n), int(k), *(round(float(x), 4) for x in (share, lo, hi)))
    if box is None and n and (datetime.now(timezone.utc).date() - z).days >= 5:  # late pictures have arrived
        keep.parent.mkdir(parents=True, exist_ok=True)
        keep.write_text(json.dumps(out.dict()))
    return out


def windows(n: int, end: date | None = None, step: int = WINDOW) -> list[tuple[date, date]]:
    end = end or datetime.now(timezone.utc).date() - timedelta(days=1)
    end = FIRST + timedelta(days=(end - FIRST).days // WINDOW * WINDOW)  # fixed blocks, so finished ones are read once
    w = [(end - timedelta(days=step * i + WINDOW), end - timedelta(days=step * i)) for i in range(n)]
    return [x for x in reversed(w) if x[0] >= FIRST]


def louder(rs: list[Reading], min_pictures: int = 8) -> dict:
    """Is the newest reading out of line with the region's own earlier ones?"""
    ok = [r for r in rs if r.pictures >= min_pictures]
    if len(ok) < 7 or ok[-1] is not rs[-1]:
        return {"state": "not enough readings", "ratio": None, "z": None}
    f = lambda r: math.asin(math.sqrt(min(1.0, r.share)))  # noqa: E731  shares are steadier on this scale
    past, now = np.array([f(r) for r in ok[:-1]]), f(ok[-1])
    mid = float(np.median(past))
    spread = max(1.4826 * float(np.median(np.abs(past - mid))), 0.02)
    z = (now - mid) / spread
    usual = float(np.median([r.share for r in ok[:-1]]))
    moved = abs(ok[-1].share - usual) >= 0.03  # a fraction of a percent is not news, however quiet the place
    state = "usual" if not moved or abs(z) < 3.5 else "louder" if z > 0 else "quieter"
    return {
        "state": state,
        "z": round(z, 1),
        "usual": round(usual, 4),
        "now": ok[-1].share,
        "ratio": round(ok[-1].share / usual, 1) if usual > 0.002 else None,
    }


def survey(
    regions: list[str] | None = None, back: int = 10, end: date | None = None, c: httpx.Client | None = None
) -> list[dict]:
    """Every region's latest 12 days against its own recent past, loudest change first."""
    c = c or client()
    ks, ws = regions or list(REGIONS), windows(back, end)
    with ThreadPoolExecutor(4) as ex:
        rs = list(ex.map(lambda kw: read(kw[0], *kw[1], c, workers=5), [(k, w) for k in ks for w in ws]))
    out = []
    for i, k in enumerate(ks):
        s = rs[i * len(ws) : (i + 1) * len(ws)]
        b = REGIONS[k][1]
        out.append(
            {
                "key": k,
                "region": REGIONS[k][0],
                "control": k in CONTROLS,
                "lat": (b[1] + b[3]) / 2,
                "lon": (b[0] + b[2]) / 2,
                "box": b,
                **louder(s),
                "readings": [r.dict() for r in s],
            }
        )
    return sorted(out, key=lambda r: -(abs(r["z"]) if r["z"] is not None else -1))
