"""Pulse: is the plant running? Read from orbit, by its own heat.

A blast furnace, coke oven or flare stack glows hot enough for the VIIRS satellites to notice on
most clear nights, for years. When it stops, the glow stops. NASA publishes every detection by
country since 2012, so each hot site on Earth has its own long heartbeat to compare against.

The trap is cloud: a cloudy month looks like a shutdown. So each site is judged against the other
steady sites around it, which sit under much the same sky. A site goes "cold" only when it is dark
on nights its neighbours were seen, for longer than its own past makes believable.

A cold site is not proof of a closure: maintenance, a switch to electric furnaces and a repaired
flare look the same. Sites that glow only now and then (most refineries) are marked unreadable.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

import httpx
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from .config import CACHE_DIR, USER_AGENT

ARCHIVE = "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{y}/viirs-snpp_{y}_{c}.csv"
LINK_KM = 1.2  # detections this close belong to one site
SKY_KM = 400.0  # how far "the same weather" reaches, fading with distance
READABLE = 0.12  # seen on at least this share of days, or silence means nothing
COLD = 1e-6  # how unbelievable the silence must be


@dataclass
class Site:
    lat: float
    lon: float
    seen: np.ndarray  # bool per day
    frp: np.ndarray  # MW per day, 0 when not seen
    name: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def rate(self) -> float:
        return float(self.seen.mean())


def fetch(country: str, year: int, client: httpx.Client | None = None) -> bytes:
    """One country-year of detections. Finished years are kept; the running year is refreshed weekly."""
    import time

    f = CACHE_DIR / "pulse" / f"{country}_{year}.csv"
    if f.exists() and (year < date.today().year - 1 or time.time() - f.stat().st_mtime < 7 * 86400):
        return f.read_bytes()
    r = (client or httpx).get(
        ARCHIVE.format(y=year, c=country), headers={"User-Agent": USER_AGENT}, timeout=90, follow_redirects=True
    )
    if r.status_code == 404:
        return b""
    r.raise_for_status()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(r.content)
    return r.content


def parse(raw: bytes) -> np.ndarray:
    """lat, lon, day number, MW."""
    rows = []
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8", "replace"))):
        if r.get("confidence") in ("l", "low"):
            continue
        try:
            rows.append(
                (float(r["latitude"]), float(r["longitude"]), date.fromisoformat(r["acq_date"]).toordinal(), float(r["frp"] or 0))
            )
        except (ValueError, KeyError):
            continue
    return np.array(rows, float).reshape(-1, 4)


def sites(pts: np.ndarray, d0: int, days: int, min_days: int = 60, min_months: int = 6) -> list[Site]:
    """Places that were hot again and again. Wildfires and field burning come and go; industry stays."""
    if not len(pts):
        return []
    mid = math.cos(math.radians(float(np.median(pts[:, 0]))))
    cell = LINK_KM / 111.2
    xy = np.column_stack([pts[:, 0], pts[:, 1] * mid])
    key = np.floor(xy / cell).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    day = pts[:, 2].astype(int) - d0
    ok = (day >= 0) & (day < days)
    pairs = np.unique(np.column_stack([inv[ok], day[ok]]), axis=0)
    hot = np.bincount(pairs[:, 0], minlength=len(uniq))
    tree = cKDTree(xy)
    taken = np.zeros(len(pts), bool)
    out = []
    for c in np.argsort(-hot):
        if hot[c] < min_days / 4:
            break
        m = (inv == c) & ~taken
        if not m.any():
            continue
        ctr = xy[m].mean(0)
        idx = np.array(tree.query_ball_point(ctr, 1.6 * cell))
        idx = idx[~taken[idx] & ok[idx]]
        seen, frp = np.zeros(days, bool), np.zeros(days)
        seen[day[idx]] = True
        np.maximum.at(frp, day[idx], pts[idx, 3])
        months = len({(d0 + int(i)) // 30 for i in np.flatnonzero(seen)})
        if seen.sum() < min_days or months < min_months:
            continue
        taken[idx] = True
        out.append(Site(float(pts[idx, 0].mean()), float(pts[idx, 1].mean()), seen, frp))
    return out


def sky(all_sites: list[Site], me: int) -> np.ndarray:
    """0..1 per day: how well this site's neighbours could be seen, relative to their usual."""
    s = all_sites[me]
    num, den = np.zeros(len(s.seen)), 1e-9
    for j, o in enumerate(all_sites):
        if j == me:
            continue
        km = math.hypot((o.lat - s.lat) * 111.2, (o.lon - s.lon) * 111.2 * math.cos(math.radians(s.lat)))
        if km < 5 or km > 2 * SKY_KM:
            continue
        w = math.exp(-km / SKY_KM * 2) * min(o.rate, 0.5)
        # a neighbour that has itself gone cold says nothing about the weather
        alive = uniform_filter1d(o.seen.astype(float), 61) > 0.25 * o.rate
        num += w * np.where(alive, o.seen / max(o.rate, 0.02), 1.0)
        den += w
    return num / den


def expected(s: Site, vis: np.ndarray, until: int, memory: int = 365) -> np.ndarray:
    """Chance per day of seeing this site if it runs as it did in the year before ``until``."""
    a = max(until - memory, 0)
    base = s.seen[a:until].mean() if until > a else 0.0
    m = vis[a:until].mean() if until > a else 1.0
    return np.clip(base * (0.25 + 0.75 * vis / max(m, 0.05)), 0.0, 0.95)


def silence(s: Site, vis: np.ndarray, at: int) -> dict:
    """Judge the unbroken dark spell that ends on day ``at`` (inclusive), using only days up to it."""
    past = np.flatnonzero(s.seen[: at + 1])
    if not len(past) or past[-1] < 120:
        return {"state": "unreadable", "why": "too little history"}
    last = int(past[-1])
    a = max(last - 365, 0)
    rate = float(s.seen[a : last + 1].mean())
    out = {"last_seen": last, "dark_days": at - last, "usual_share": round(rate, 3)}
    if rate < READABLE:
        return {**out, "state": "unreadable", "why": "glows too rarely for silence to mean anything"}
    p = expected(s, vis, last + 1)[last + 1 : at + 1]
    logp = float(np.log1p(-p).sum())
    # Nights are not independent (weather, repairs): shrink by how clumped its own past gaps were.
    gaps = np.diff(np.flatnonzero(s.seen[a : last + 1]))
    clump = max(float(gaps.var() / max((1 - rate) / rate**2, 1e-6)) if len(gaps) > 5 else 1.0, 1.0)
    chance = math.exp(max(logp / math.sqrt(clump), -700))
    longest = int(gaps.max()) if len(gaps) else 0
    cold = chance < COLD and (at - last) > 1.5 * longest
    return {**out, "chance": chance, "longest_gap": longest, "state": "cold" if cold else "running"}


def went_cold(s: Site, vis: np.ndarray, step: int = 7) -> list[tuple[int, int]]:
    """Every (day the alarm would have sounded, last day seen), walking forward without peeking."""
    out, armed = [], True
    for at in range(200, len(s.seen), step):
        r = silence(s, vis, at)
        if r["state"] == "cold" and armed:
            out.append((at, r["last_seen"]))
            armed = False
        elif r["state"] == "running" and r["dark_days"] < step:
            armed = True
    return out


def load(countries: list[str], years: list[int]) -> tuple[list[Site], int]:
    from concurrent.futures import ThreadPoolExecutor

    with httpx.Client() as c, ThreadPoolExecutor(4) as ex:
        raw = list(ex.map(lambda q: parse(fetch(*q, c)), [(k, y) for k in countries for y in years]))
    pts = np.concatenate(raw) if raw else np.zeros((0, 4))
    if not len(pts):
        raise ValueError(f"no heat archive for {', '.join(countries)}")
    d0 = date(min(years), 1, 1).toordinal()
    return sites(pts, d0, int(pts[:, 2].max()) - d0 + 1), d0


def day(d0: int, i: int) -> str:
    return (date.fromordinal(d0) + timedelta(days=i)).isoformat()


# --------------------------------------------------------------------------- a whole country

ALIASES = {
    "uk": "United_Kingdom",
    "great_britain": "United_Kingdom",
    "usa": "United_States",
    "us": "United_States",
    "america": "United_States",
    "czechia": "Czech_Republic",
    "russia": "Russian_Federation",
    "south_korea": "Republic_of_Korea",
    "uae": "United_Arab_Emirates",
}
# What the glowing thing can be, likeliest first. Matched against the type of place, not its name:
# a steelworks museum doesn't glow, and neither does a solar farm.
INDUSTRY = (
    "steel",
    "ironworks",
    "iron and steel",
    "metallurg",
    "smelter",
    "coke",
    "cokery",
    "refinery",
    "petrochemical",
    "lng",
    "gas processing",
    "gas field",
    "oil field",
    "cement",
    "glass",
    "foundry",
    "chemical plant",
    "fertili",
    "power station",
    "power plant",
    "factory",
    "manufactur",
    "industrial",
    "colliery",
    "coal mine",
    "landfill",
    "business",
    "enterprise",
)
NOT_HOT = (
    "proposed",
    "museum",
    "monument",
    "memorial",
    "solar",
    "photovoltaic",
    "wind",
    "hydro",
    "nuclear",
    "explosion",
    "accident",
    "street",
    "station building",
    "spoil",
    "listed",
    "chapel",
    "club",
    "stadium",
    "tram",
    "railway",
)
WD = "https://query.wikidata.org/sparql"
WD_Q = """SELECT ?i ?iLabel ?tLabel ?d WHERE {{
  SERVICE wikibase:around {{ ?i wdt:P625 ?c . bd:serviceParam wikibase:center "Point({lon} {lat})"^^geo:wktLiteral ;
    wikibase:radius "{km}" ;
    wikibase:distance ?d . }}
  ?i wdt:P31 ?t .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,de,fr,it,es,pl,cs,ru,uk" }} }} ORDER BY ?d LIMIT 400"""


def label(rows: list[tuple[str, str, float]]) -> tuple[str, str]:
    """(name, kind) of the likeliest thing glowing, from (name, type, km). A volcano nearby wins outright."""
    for name, kind, km in rows:
        if "volcano" in kind.lower() and km < 12:
            return name, "volcano"
    best: tuple[float, str, str] | None = None
    for name, kind, km in rows:
        k = kind.lower()
        if km > 3.5 or re.fullmatch(r"Q\d+", name) or any(w in f"{k} {name.lower()}" for w in NOT_HOT):
            continue
        rank = next((i for i, w in enumerate(INDUSTRY) if w in k), None)
        if rank is not None and (best is None or rank + 3 * km < best[0]):
            best = (rank + 3 * km, name, kind)
    return (best[1], best[2]) if best else ("", "")


def identify(s: Site, client: httpx.Client) -> None:
    """Put a name to a hot spot from Wikidata, once; a failure leaves it unnamed."""
    import json

    f = CACHE_DIR / "pulse" / f"plant_{s.lat:.2f}_{s.lon:.2f}.json"
    if f.exists():
        s.name, s.extra["kind"] = json.loads(f.read_text())
        return
    rows = []
    try:
        for km in (3.5, 12):
            r = client.get(
                WD, params={"query": WD_Q.format(lat=round(s.lat, 4), lon=round(s.lon, 4), km=km), "format": "json"}, timeout=25
            )
            r.raise_for_status()
            b = r.json()["results"]["bindings"]
            rows += [
                (x["iLabel"]["value"], x["tLabel"]["value"], float(x["d"]["value"]))
                for x in b
                if km < 4 or "volcano" in x["tLabel"]["value"].lower()
            ]
    except (httpx.HTTPError, ValueError, KeyError):
        s.extra["kind"] = ""
        return
    s.name, s.extra["kind"] = label(rows)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps([s.name, s.extra["kind"]]))


def assess(country: str, years: int = 5, name: bool = True) -> dict:
    """Every steady heat source in a country, judged on the archive's last day."""
    from concurrent.futures import ThreadPoolExecutor

    from .gazetteer import near

    key = country.strip().replace(" ", "_")
    key = ALIASES.get(key.lower(), key)
    this = date.today().year
    ys = list(range(this - years, this + 1))
    found, d0 = load([key], ys)
    if not found:
        return {
            "country": key.replace("_", " "),
            "until": None,
            "sites": [],
            "counts": {},
            "note": "No steady heat source in this country's archive.",
        }
    n = len(found[0].seen)
    judged = []
    for i, s in enumerate(found):
        judged.append((s, silence(s, sky(found, i), n - 1)))
    order = {"cold": 0, "running": 1, "unreadable": 2}
    judged.sort(key=lambda x: (order[x[1]["state"]], -x[0].seen.sum()))
    top = [s for s, r in judged if r["state"] == "cold"][:40] + [s for s, r in judged if r["state"] == "running"][:20]
    if name:
        with httpx.Client(headers={"User-Agent": USER_AGENT}) as c, ThreadPoolExecutor(3) as ex:
            list(ex.map(lambda s: identify(s, c), top))
    months = [(date.fromordinal(d0 + i).year - ys[0]) * 12 + date.fromordinal(d0 + i).month - 1 for i in range(n)]
    out = []
    for s, r in judged:
        if s.extra.get("kind") == "volcano":
            continue
        beat = np.bincount(months, weights=s.seen, minlength=months[-1] + 1).astype(int).tolist()
        row = {
            "lat": round(s.lat, 4),
            "lon": round(s.lon, 4),
            "name": s.name,
            "kind": s.extra.get("kind", ""),
            "place": near(s.lat, s.lon)[0],
            "state": r["state"],
            "beat": beat,
            "usual_share": r.get("usual_share", 0),
            "why": r.get("why", ""),
            "mw": round(float(np.median(s.frp[s.seen])), 1),
        }
        if "last_seen" in r:
            row |= {"last_seen": day(d0, r["last_seen"]), "dark_days": r["dark_days"]}
        out.append(row)
    until = day(d0, n - 1)
    return {
        "country": key.replace("_", " "),
        "from": date.fromordinal(d0).isoformat()[:7],
        "until": until,
        "sites": out,
        "counts": {k: sum(r["state"] == k for r in out) for k in order},
        "note": f"NASA's open archive runs to {until}. "
        "Cold means the glow stopped for longer than cloud or this site's own habits explain. "
        "It can be a closure, long repairs or a switch to electric furnaces.",
    }
