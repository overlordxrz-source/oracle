"""Orbit Watch: which satellites moved on purpose, and which sit suspiciously close to another.

The US Space Force publishes where every tracked object is, several times a day, and CelesTrak passes
it on without a key. An engine burn shows as a step in the orbit's height or tilt that neither drag nor
the next measurement explains. Oracle keeps every element set it sees, because the free source only
serves the newest one: the history starts the day you start.

Two questions:
  burns       a step in height (metres) or tilt between the fits before and after it
  companions  pairs from different owners that stay close at low relative speed, found by propagating
              both orbits (SGP4); in the geostationary belt, satellites sharing a slot

Honest limits: element sets are good to about a kilometre, so "close" means tens of kilometres, not a
docking. Electric thrusters push gently for weeks and show as a drift, not a step. Most US military
satellites are simply absent from the public list.
"""

from __future__ import annotations

import csv
import io
import math
import sqlite3
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np

from .config import CACHE_DIR, USER_AGENT

GP = "https://celestrak.org/NORAD/elements/gp.php"
SATCAT = "https://celestrak.org/pub/satcat.csv"
MU = 398600.4418  # km3/s2
RE = 6378.137
J2 = 1.08262668e-3
SIDE = 6  # element sets on each side of a step
STEP_M, STEP_SIGMA = 20.0, 8.0  # fitted on SPOT-4, checked on others: see README
TILT_DEG, TILT_SIGMA = 0.02, 8.0
MIN_PULL_S = 2 * 3600  # CelesTrak asks for no more than one download per update


@dataclass
class Burn:
    norad: int
    t: float  # unix seconds, between the two element sets around the step
    da_m: float  # change of mean height
    di_deg: float
    dv_ms: float  # least speed change that explains it
    sigma: float
    name: str = ""
    owner: str = ""

    def dict(self) -> dict:
        return asdict(self) | {"when": f"{datetime.fromtimestamp(self.t, timezone.utc):%Y-%m-%d %H:%MZ}"}


def height(n: np.ndarray, e: np.ndarray, i: np.ndarray) -> np.ndarray:
    """Mean semi-major axis in km from the published mean motion (revs/day), Earth's bulge removed."""
    n0 = np.asarray(n) * 2 * math.pi / 86400
    a = (MU / n0**2) ** (1 / 3)
    c = np.cos(np.radians(i))
    d = 0.75 * J2 * (RE / a) ** 2 * (3 * c * c - 1) / (1 - np.asarray(e) ** 2) ** 1.5
    return a * (1 - 2 / 3 * d)


def _sides(t: np.ndarray, y: np.ndarray, k: int) -> tuple[float, float]:
    """Step at index k (between k-1 and k): two parallel lines, robust. Returns step and its error."""
    a, b = slice(max(0, k - SIDE), k), slice(k, k + SIDE)
    mid = (t[k - 1] + t[k]) / 2
    s = [np.median(np.diff(y[w]) / np.diff(t[w])) for w in (a, b) if len(t[w]) > 2]
    slope = float(np.median(s)) if s else 0.0
    ra, rb = y[a] - slope * (t[a] - mid), y[b] - slope * (t[b] - mid)
    ma, mb = np.median(ra), np.median(rb)
    noise = 1.4826 * np.median(np.abs(np.concatenate([ra - ma, rb - mb])))
    return float(mb - ma), float(noise)


def burns(norad: int, el: np.ndarray, name: str = "", owner: str = "") -> list[Burn]:
    """Steps in one satellite's history. `el` rows: unix time, revs/day, eccentricity, inclination."""
    el = el[np.argsort(el[:, 0])]
    el = el[np.concatenate([[True], np.diff(el[:, 0]) > 600])]
    if len(el) < 2 * SIDE - 2:
        return []
    t, a, inc = el[:, 0] / 86400, height(el[:, 1], el[:, 2], el[:, 3]) * 1000, el[:, 3]
    v = math.sqrt(MU / (np.median(a) / 1000)) * 1000
    cand = []
    for k in range(3, len(t) - 2):
        if t[k] - t[k - 1] > 4 or t[min(len(t) - 1, k + 2)] - t[max(0, k - 3)] > 12:
            continue  # too little data to call it a step
        da, na = _sides(t, a, k)
        di, ni = _sides(t, inc, k)
        # The step must sit here, not just nearby: the two neighbours on each side must differ.
        here = np.median(a[k : k + 2]) - np.median(a[k - 2 : k])
        sa = abs(da) / max(na, STEP_M / STEP_SIGMA) if here * da > 0 and abs(here) > 0.5 * abs(da) else 0
        si = abs(di) / max(ni, TILT_DEG / TILT_SIGMA)
        if (abs(da) >= STEP_M and sa >= STEP_SIGMA) or (abs(di) >= TILT_DEG and si >= TILT_SIGMA):
            dv = math.hypot(v * da / (2 * np.median(a)), v * math.radians(di) if si >= TILT_SIGMA else 0)
            cand.append(
                Burn(
                    norad,
                    float((t[k - 1] + t[k]) / 2 * 86400),
                    round(da, 1),
                    round(di, 4),
                    round(dv, 3),
                    round(max(sa, si), 1),
                    name,
                    owner,
                )
            )
    out: list[Burn] = []
    for b in sorted(cand, key=lambda b: -b.sigma):  # strongest first, one per 1.5 days
        if all(abs(b.t - o.t) > 1.5 * 86400 for o in out):
            out.append(b)
    return sorted(out, key=lambda b: b.t)


# ---- keeping every element set seen ----------------------------------------------------------

GROUPS = ("geo", "military", "active")
FIELDS = "norad epoch n e i raan argp ma bstar".split()


class Elements:
    """A small local archive. The free source serves only today's orbits; yesterday's exist only if kept."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else CACHE_DIR / "orbits.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.db.executescript(
            "CREATE TABLE IF NOT EXISTS el(norad INT, epoch REAL, n REAL, e REAL, i REAL, raan REAL, argp REAL, ma REAL, bstar REAL,"  # noqa: E501
            " PRIMARY KEY(norad, epoch)) WITHOUT ROWID;"
            "CREATE TABLE IF NOT EXISTS sat(norad INT PRIMARY KEY, name TEXT, intl TEXT, owner TEXT DEFAULT '');"
            "CREATE TABLE IF NOT EXISTS pull(what TEXT PRIMARY KEY, at REAL, note TEXT);"
        )

    def close(self) -> None:
        self.db.close()

    def due(self, what: str, every_s: float) -> bool:
        r = self.db.execute("SELECT at FROM pull WHERE what=?", (what,)).fetchone()
        return r is None or time.time() - r[0] >= every_s

    def _pulled(self, what: str, note: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO pull VALUES(?,?,?)", (what, time.time(), note))
        self.db.commit()

    def add_csv(self, text: str) -> int:
        rows, sats = [], []
        for r in csv.DictReader(io.StringIO(text)):
            try:
                t = datetime.fromisoformat(r["EPOCH"]).replace(tzinfo=timezone.utc).timestamp()
                rows.append(
                    (int(r["NORAD_CAT_ID"]), round(t, 3))
                    + tuple(
                        float(r[k])
                        for k in (
                            "MEAN_MOTION",
                            "ECCENTRICITY",
                            "INCLINATION",
                            "RA_OF_ASC_NODE",
                            "ARG_OF_PERICENTER",
                            "MEAN_ANOMALY",
                            "BSTAR",
                        )
                    )
                )
                sats.append((int(r["NORAD_CAT_ID"]), r["OBJECT_NAME"], r["OBJECT_ID"]))
            except (KeyError, ValueError, TypeError):
                continue
        before = self.db.total_changes
        self.db.executemany("INSERT OR IGNORE INTO el VALUES(?,?,?,?,?,?,?,?,?)", rows)
        added = self.db.total_changes - before
        self.db.executemany(
            "INSERT INTO sat(norad,name,intl) VALUES(?,?,?) ON CONFLICT(norad) DO UPDATE SET name=excluded.name, intl=excluded.intl",  # noqa: E501
            sats,
        )
        self.db.commit()
        return added

    def pull(self, client: httpx.Client | None = None, groups: tuple[str, ...] = GROUPS) -> dict:
        """Fetch what is due. Never asks CelesTrak twice for the same update: it blocks clients that do."""
        c = client or httpx.Client(timeout=90, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
        out = {}
        for g in groups:
            if not self.due(g, MIN_PULL_S * (4 if g == "active" else 1.05)):
                out[g] = "fresh"
                continue
            try:
                r = c.get(GP, params={"GROUP": g, "FORMAT": "csv"})
            except httpx.HTTPError as e:
                out[g] = f"failed: {type(e).__name__}"
                continue
            if r.status_code == 200 and r.text.startswith("OBJECT_NAME"):
                out[g] = self.add_csv(r.text)
                self._pulled(g, f"{out[g]} new")
            else:  # 403 here means "no newer data yet"; wait the full time before asking again
                out[g] = "no newer data" if "not updated" in r.text else f"refused ({r.status_code})"
                self._pulled(g, out[g])
        if self.due("satcat", 7 * 86400):
            try:
                r = c.get(SATCAT)
                r.raise_for_status()
                own = [(x["OWNER"], int(x["NORAD_CAT_ID"])) for x in csv.DictReader(io.StringIO(r.text)) if not x["DECAY_DATE"]]
                self.db.executemany(
                    "INSERT INTO sat(owner,norad) VALUES(?,?) ON CONFLICT(norad) DO UPDATE SET owner=excluded.owner", own
                )
                self._pulled("satcat", f"{len(own)} owners")
                out["owners"] = len(own)
            except (httpx.HTTPError, KeyError, ValueError) as e:
                out["owners"] = f"failed: {type(e).__name__}"
        return out

    def latest(self, max_age_days: float = 10) -> list[dict]:
        q = (
            "SELECT el.*, sat.name, sat.intl, sat.owner FROM el JOIN (SELECT norad nn, MAX(epoch) me FROM el GROUP BY norad) m"
            " ON el.norad=m.nn AND el.epoch=m.me JOIN sat ON sat.norad=el.norad WHERE el.epoch>?"
        )
        cols = [*FIELDS, "name", "intl", "owner"]
        return [dict(zip(cols, r, strict=True)) for r in self.db.execute(q, (time.time() - max_age_days * 86400,))]

    def history(self, norad: int, days: float = 60) -> np.ndarray:
        q = "SELECT epoch,n,e,i FROM el WHERE norad=? AND epoch>? ORDER BY epoch"
        return np.array(self.db.execute(q, (norad, time.time() - days * 86400)).fetchall(), float).reshape(-1, 4)

    def status(self) -> dict:
        n, s, a, b = self.db.execute("SELECT COUNT(*), COUNT(DISTINCT norad), MIN(epoch), MAX(epoch) FROM el").fetchone()
        first = self.db.execute("SELECT MIN(at) FROM pull").fetchone()[0]
        return {
            "element_sets": n,
            "satellites": s,
            "newest": b and f"{datetime.fromtimestamp(b, timezone.utc):%Y-%m-%d %H:%MZ}",
            "last_pull_days_after_first": round((time.time() - first) / 86400, 1) if first else None,
            "pulls": dict(self.db.execute("SELECT what, note FROM pull").fetchall()),
        }


# ---- companions ------------------------------------------------------------------------------

# Craft known in open sources for inspecting, relaying or listening, or run by a military. A label, not an accusation.
STATE = ("LUCH", "OLYMP", "COSMOS", "SHIJIAN", "SHIYAN", "TJS", "USA ", "(USA", "GSSAP", "YAOGAN", "NROL", "SJ-", "SY-")
BLOCS = {
    "SES": "commercial",
    "ITSO": "commercial",
    "EUTE": "commercial",
    "IM": "commercial",
    "O3B": "commercial",
    "CIS": "Russia",
    "PRC": "China",
    "US": "United States",
}


@dataclass
class Pair:
    a: str
    b: str
    a_norad: int
    b_norad: int
    a_owner: str
    b_owner: str
    kind: str  # "geostationary slot" or "same orbit"
    min_km: float  # closest in the next day
    max_km: float
    speed_ms: float  # relative speed at the closest point
    lon: float | None = None
    state: bool = False  # one of the two is a state craft, the other belongs to someone else
    note: str = ""

    def dict(self) -> dict:
        return asdict(self)


def is_state(name: str) -> bool:
    return any(k in name.upper() for k in STATE)


def _sgp4(r: dict):
    from sgp4.api import WGS72, Satrec

    s = Satrec()
    k = math.radians(1)
    epoch = r["epoch"] / 86400 + 7306  # days since 1949-12-31, from unix time
    s.sgp4init(
        WGS72,
        "i",
        min(r["norad"], 339999),
        epoch,
        r["bstar"],
        0,
        0,
        r["e"],
        r["argp"] * k,
        r["i"] * k,
        r["ma"] * k,
        r["n"] * 2 * math.pi / 1440,
        r["raan"] * k,
    )
    return s


def track(rows: list[dict], t0: float, hours: float = 24, step_s: float = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions (km) and speeds (km/s) in the inertial frame: sats x times x 3."""
    from sgp4.api import SatrecArray

    t = t0 + np.arange(0, hours * 3600 + 1, step_s)
    jd = np.full(len(t), 2440587.5)
    err, p, v = SatrecArray([_sgp4(r) for r in rows]).sgp4(jd, t / 86400)
    p[err != 0] = np.nan
    return t, p, v


def longitude(r: dict) -> float:
    g = 280.46061837 + 360.98564736629 * (r["epoch"] / 86400 + 2440587.5 - 2451545)
    return (r["raan"] + r["argp"] + r["ma"] - g + 180) % 360 - 180


def companions(rows: list[dict], now: float | None = None, near_km: float = 60.0, slow_ms: float = 40.0) -> list[Pair]:
    """Pairs from different owners and different launches that keep close at low relative speed."""
    from scipy.spatial import cKDTree

    now = now or time.time()
    out: list[Pair] = []
    a = np.array([float(height(r["n"], r["e"], r["i"])) for r in rows])
    geo = np.array([abs(r["n"] - 1.0027) < 0.02 and r["e"] < 0.05 for r in rows])
    i, o = np.radians([r["i"] for r in rows]), np.radians([r["raan"] for r in rows])
    # Same plane (the direction the orbit faces) and same height, as one 4-number address: 1 unit = the limit.
    plane = np.column_stack([np.sin(i) * np.sin(o), -np.sin(i) * np.cos(o), np.cos(i)]) / math.radians(0.35)
    low = np.flatnonzero(~geo & (a < 45000))
    pairs: set[tuple[int, int]] = set()
    if len(low) > 1:
        for x, y in cKDTree(np.column_stack([plane[low], a[low] / 12.0])).query_pairs(1.0):
            pairs.add((int(low[x]), int(low[y])))
    lon = np.array([longitude(r) if g else np.nan for r, g in zip(rows, geo, strict=True)])
    g = np.flatnonzero(geo)
    g = g[np.argsort(lon[g])]
    for k, x in enumerate(g):
        for y in g[k + 1 :]:
            if lon[y] - lon[x] > 0.25:
                break
            pairs.add((int(x), int(y)))

    def foreign(x: int, y: int) -> bool:
        p, q = rows[x], rows[y]
        same_launch = p["intl"][:8] == q["intl"][:8] and p["intl"]
        family = p["name"][:5] == q["name"][:5]
        return bool(p["owner"] and q["owner"]) and p["owner"] != q["owner"] and not same_launch and not family

    todo = [(x, y) for x, y in pairs if foreign(x, y)]
    if not todo:
        return []
    idx = sorted({k for p in todo for k in p})
    at = {k: n for n, k in enumerate(idx)}
    _, pos, vel = track([rows[k] for k in idx], now, step_s=120)
    for x, y in todo:
        d = np.linalg.norm(pos[at[x]] - pos[at[y]], axis=1)
        if not np.isfinite(d).any():
            continue
        k = int(np.nanargmin(d))
        v = float(np.linalg.norm(vel[at[x], k] - vel[at[y], k]) * 1000)
        p, q = rows[x], rows[y]
        if is_state(q["name"]) and not is_state(p["name"]):
            p, q, x, y = q, p, y, x
        slot = bool(geo[x] and geo[y])
        if d[k] > (near_km * 1.5 if slot else near_km) or v > (slow_ms if not slot else 400):
            continue
        out.append(
            Pair(
                p["name"],
                q["name"],
                p["norad"],
                q["norad"],
                p["owner"],
                q["owner"],
                "geostationary slot" if slot else "same orbit",
                round(float(d[k]), 1),
                round(float(np.nanmax(d)), 1),
                round(v, 1),
                round(float(lon[x]), 2) if slot else None,
                is_state(p["name"]),
            )
        )
    return sorted(out, key=lambda p: (not p.state, p.min_km))


def moving(rows: list[dict], least: float = 0.25) -> list[dict]:
    """State craft in the geostationary belt that are changing slot now, by how fast they drift."""
    out = []
    for r in rows:
        if 0.9 < r["n"] < 1.1 and r["e"] < 0.05 and is_state(r["name"]) and r["owner"]:
            d = (r["n"] - 1.0027379) * 360
            if abs(d) >= least:
                out.append({"name": r["name"], "norad": r["norad"], "owner": r["owner"], "lon": round(longitude(r), 1), "deg_per_day": round(d, 2)})  # noqa: E501
    return sorted(out, key=lambda x: -abs(x["deg_per_day"]))


def survey(el: Elements, days: float = 30) -> dict:
    """Everything Orbit Watch can say now. Burns need a week or more of recorded history."""
    rows = el.latest()
    pairs = companions(rows)
    owner = {r["norad"]: r for r in rows}
    want = {n for n, r in owner.items() if is_state(r["name"])} | {n for p in pairs for n in (p.a_norad, p.b_norad)}
    found = [b for n in sorted(want) for b in burns(n, el.history(n, days), owner[n]["name"], owner[n]["owner"])]
    return {
        "satellites": len(rows), "pairs": [p.dict() for p in pairs], "moving": moving(rows),
        "burns": [b.dict() for b in sorted(found, key=lambda b: -b.t)[:80]], "record": el.status(),
        "note": "Close means tens of kilometres: public orbits are good to about one. Sharing a slot is common and mostly innocent.",  # noqa: E501
    }  # fmt: skip
