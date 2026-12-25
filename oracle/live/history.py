"""Years of daily history for each hotspot: the raw material of the tripwire.

Four independent, keyless senses, plus the ground truth they are judged against:

  news   events reported there each day: threats, posturing, fighting (GDELT)
  jam    share of aircraft that lost GPS accuracy over it (gpsjam.org)
  net    hours of internet outage (IODA, Georgia Tech)
  ships  daily transits of the strait next to it (IMF PortWatch, from AIS)
  dead   people killed in organised violence (UCDP, Uppsala University) - the truth, a month late
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import httpx

from ..config import CACHE_DIR, USER_AGENT
from ..http import log

UTC = timezone.utc
RAW = CACHE_DIR / "tripwire"


@dataclass(frozen=True)
class Hotspot:
    key: str
    name: str
    countries: tuple[str, ...]  # as UCDP spells them
    bbox: tuple[float, float, float, float]  # west, south, east, north
    iso: tuple[str, ...]
    straits: tuple[str, ...] = ()  # as PortWatch spells them

    @property
    def center(self) -> tuple[float, float]:
        w, s, e, n = self.bbox
        return (s + n) / 2, (w + e) / 2


H = Hotspot
HOTSPOTS: dict[str, Hotspot] = {
    h.key: h
    for h in [
        H("ukraine", "Ukraine", ("Ukraine",), (22, 44.3, 40.3, 52.4), ("UA",), ("Bosporus Strait",)),
        H("russia", "Western Russia", ("Russia (Soviet Union)",), (28, 43, 52, 60), ("RU",), ("Kerch Strait",)),
        H("israel", "Israel and Gaza", ("Israel",), (34, 29.4, 35.9, 33.4), ("IL", "PS")),
        H("lebanon", "Lebanon", ("Lebanon",), (35, 33, 36.7, 34.7), ("LB",)),
        H("syria", "Syria", ("Syria",), (35.6, 32.3, 42.4, 37.3), ("SY",)),
        H("iraq", "Iraq", ("Iraq",), (38.8, 29, 48.6, 37.4), ("IQ",)),
        H("iran", "Iran", ("Iran",), (44, 25, 63.3, 39.8), ("IR",), ("Strait of Hormuz",)),
        H("yemen", "Yemen and the Red Sea", ("Yemen (North Yemen)",), (41.5, 12, 53, 19), ("YE",), ("Bab el-Mandeb Strait",)),
        H("kashmir", "India-Pakistan border", ("India", "Pakistan"), (70, 28, 78, 36.5), ("PK",)),
        H("pakistan", "Pakistan", ("Pakistan",), (61, 24, 74.5, 37), ("PK",)),
        H("afghanistan", "Afghanistan", ("Afghanistan",), (60.5, 29.4, 75, 38.5), ("AF",)),
        H("myanmar", "Myanmar", ("Myanmar (Burma)",), (92, 9.8, 101.2, 28.5), ("MM",)),
        H("sudan", "Sudan", ("Sudan",), (21.8, 8.7, 38.6, 22.2), ("SD",)),
        H("southsudan", "South Sudan", ("South Sudan",), (24, 3.5, 36, 12.2), ("SS",)),
        H("ethiopia", "Ethiopia", ("Ethiopia",), (33, 3.4, 48, 14.9), ("ET",)),
        H("somalia", "Somalia", ("Somalia",), (41, -1.7, 51.4, 12), ("SO",)),
        H("congo", "Eastern Congo", ("DR Congo (Zaire)",), (26, -8, 31.5, 4), ("CD",)),
        H("mali", "Mali", ("Mali",), (-12.3, 10, 4.3, 25), ("ML",)),
        H("burkina", "Burkina Faso", ("Burkina Faso",), (-5.6, 9.4, 2.4, 15.1), ("BF",)),
        H("niger", "Niger", ("Niger",), (0.1, 11.6, 16, 23.6), ("NE",)),
        H("nigeria", "Nigeria", ("Nigeria",), (2.6, 4.2, 14.7, 13.9), ("NG",)),
        H("mozambique", "Mozambique", ("Mozambique",), (30.2, -26.9, 40.9, -10.4), ("MZ",)),
        H("libya", "Libya", ("Libya",), (9.3, 19.5, 25.2, 33.2), ("LY",)),
        H("caucasus", "Armenia-Azerbaijan", ("Armenia", "Azerbaijan"), (43.4, 38.4, 50.5, 41.9), ("AM", "AZ")),
        H("haiti", "Haiti", ("Haiti",), (-74.5, 18, -71.6, 20.1), ("HT",)),
        H("colombia", "Colombia", ("Colombia",), (-79, -4.2, -66.8, 12.5), ("CO",)),
        H("venezuela", "Venezuela", ("Venezuela",), (-73.4, 0.6, -59.8, 12.3), ("VE",)),
        H("taiwan", "Taiwan Strait", ("Taiwan",), (117, 21, 123, 26.5), ("TW",), ("Taiwan Strait",)),
        H("korea", "Korea", ("North Korea", "South Korea"), (124, 33, 131, 43), ("KR",), ("Korea Strait",)),
    ]
}  # fmt: skip
PORTWATCH = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Chokepoints_Data/FeatureServer/0/query"


def _client(timeout: float = 60) -> httpx.Client:
    return httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT}, transport=httpx.HTTPTransport(retries=2))


def days(start: date, end: date) -> list[str]:
    return [(start + timedelta(d)).isoformat() for d in range((end - start).days + 1)]


# --------------------------------------------------------------------------- senses


def ships(start: date, end: date, straits: set[str] | None = None) -> dict[str, dict[str, int]]:
    """strait -> day -> ships through it."""
    want = straits or {s for h in HOTSPOTS.values() for s in h.straits}
    names = ",".join("'" + s.replace("'", "''") + "'" for s in sorted(want))
    out: dict[str, dict[str, int]] = defaultdict(dict)
    with _client() as c:
        skip = 0
        while True:
            q = {"where": f"portname IN ({names}) AND date >= DATE '{start}' AND date <= DATE '{end}'", "outFields": "date,portname,n_total",
                 "orderByFields": "ObjectId", "resultOffset": skip, "resultRecordCount": 1000, "f": "json"}  # fmt: skip
            d = c.get(PORTWATCH, params=q).json()
            if "error" in d:
                raise RuntimeError(f"PortWatch: {d['error'].get('message')}")
            for f in d["features"]:
                a = f["attributes"]
                out[a["portname"]][str(a["date"])[:10]] = int(a["n_total"] or 0)
            skip += len(d["features"])
            if not d.get("exceededTransferLimit") or not d["features"]:
                return dict(out)


def jam_day(day: str, c: httpx.Client | None = None) -> dict[str, tuple[int, int]] | None:
    """hotspot -> (aircraft that lost accuracy, all aircraft) on one day; None when there's no map."""
    import h3

    own = c or _client()
    try:
        r = own.get(f"https://gpsjam.org/data/{day}-h3_4.csv")
        if r.status_code != 200 or not r.text.startswith("hex"):
            return None
        tot: dict[str, list[int]] = {k: [0, 0] for k in HOTSPOTS}
        for row in csv.reader(io.StringIO(r.text)):
            if row[0] == "hex":
                continue
            lat, lon = _where(row[0], h3)
            good, bad = int(row[1]), int(row[2])
            for k in _spots_at(round(lat, 1), round(lon, 1)):
                tot[k][0] += max(bad - 1, 0)  # one bad aircraft can just be a bad aircraft
                tot[k][1] += good + bad
        return {k: (v[0], v[1]) for k, v in tot.items()}
    finally:
        if c is None:
            own.close()


_CELLS: dict[str, tuple[float, float]] = {}
_AT: dict[tuple[float, float], tuple[str, ...]] = {}


def _where(cell: str, h3) -> tuple[float, float]:
    if cell not in _CELLS:
        _CELLS[cell] = h3.cell_to_latlng(cell)
    return _CELLS[cell]


def _spots_at(lat: float, lon: float) -> tuple[str, ...]:
    k = (lat, lon)
    if k not in _AT:
        _AT[k] = tuple(h.key for h in HOTSPOTS.values() if h.bbox[0] <= lon <= h.bbox[2] and h.bbox[1] <= lat <= h.bbox[3])
    return _AT[k]


# CAMEO event families, from talk to violence. Threats and posturing are what comes before.
FAMILIES = {"13": "threat", "15": "posture", "12": "cold", "16": "cold", "17": "cold", "18": "fight", "19": "fight", "20": "fight"}
GROUPS = ("threat", "posture", "cold", "fight", "all")


def news_day(day: str, c: httpx.Client | None = None) -> dict[str, list[int]] | None:
    """hotspot -> events reported there on one day, by family (GDELT daily file); "world" is the total."""
    own = c or _client(120)
    try:
        r = own.get(f"https://data.gdeltproject.org/events/{day.replace('-', '')}.export.CSV.zip")
        if r.status_code == 404:
            return None
        r.raise_for_status()
    finally:
        if c is None:
            own.close()
    return count_events(r.content)


def count_events(blob: bytes) -> dict[str, list[int]]:
    z = zipfile.ZipFile(io.BytesIO(blob))
    out = {k: [0] * len(GROUPS) for k in (*HOTSPOTS, "world")}
    for ln in z.read(z.namelist()[0]).split(b"\n"):
        f = ln.split(b"\t")
        if len(f) < 58 or not f[53] or not f[54]:
            continue
        try:
            spots = _spots_at(round(float(f[53]), 1), round(float(f[54]), 1))
        except ValueError:
            continue
        g = FAMILIES.get(f[28].decode())
        for k in (*spots, "world"):
            out[k][4] += 1
            if g:
                out[k][GROUPS.index(g)] += 1
    return out


def outages(iso: str, start: date, end: date, c: httpx.Client | None = None) -> dict[str, float]:
    """day -> hours of internet outage seen by routing (BGP) or active probing."""
    own = c or _client()
    t0, t1 = (int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp()) for d in (start, end + timedelta(1)))
    out: dict[str, float] = defaultdict(float)
    try:
        d = own.get("https://api.ioda.inetintel.cc.gatech.edu/v2/outages/events",
                    params={"entityType": "country", "entityCode": iso, "from": t0, "until": t1, "limit": 2000}).json()  # fmt: skip
        for e in d.get("data") or []:
            # Longer than a week is a baseline that moved, not an outage still running.
            if e["datasource"] not in ("bgp", "ping-slash24") or not 1800 <= e["duration"] <= 7 * 86400:
                continue
            a, b = max(e["start"], t0), min(e["start"] + e["duration"], t1)
            while a < b:
                day = datetime.fromtimestamp(a, UTC)
                nxt = int((day.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(1)).timestamp())
                out[day.date().isoformat()] += (min(b, nxt) - a) / 3600
                a = nxt
        return {k: round(min(v, 48), 1) for k, v in out.items()}
    finally:
        if c is None:
            own.close()


# --------------------------------------------------------------------------- the truth


def _count(text: io.TextIOBase, out: dict, seen: set[str], first_year: int) -> None:
    """Add a UCDP file. An event dated to a week or a month is spread evenly over it,
    or every month would seem to end in a massacre."""
    for r in csv.DictReader(text):
        if not r.get("id") or r["id"] in seen:
            continue
        day = r["date_end"][:10]
        if int(day[:4]) < first_year or int(r.get("date_prec") or 1) > 4:  # "sometime this year" helps nobody
            continue
        seen.add(r["id"])
        over = days(max(date.fromisoformat(r["date_start"][:10]), date(first_year, 1, 1)), date.fromisoformat(day))
        lat, lon, n = float(r["latitude"]), float(r["longitude"]), int(float(r["best"] or 0))
        for h in HOTSPOTS.values():
            w, s, e, nn = h.bbox
            if r["country"] in h.countries and w <= lon <= e and s <= lat <= nn:
                for x in over:
                    out[h.key][x] += n / len(over)


CANDIDATE = "https://ucdp.uu.se/downloads/candidateged/GEDEvent_v{y}_0_{m}.csv"


def _rounded(out: dict) -> dict[str, dict[str, float]]:
    return {k: {d: round(n, 2) for d, n in sorted(v.items())} for k, v in out.items()}


def deaths(first_year: int = 2021) -> dict[str, dict[str, float]]:
    """hotspot -> day -> people killed in organised violence (UCDP best estimate)."""
    out: dict[str, dict[str, float]] = {k: defaultdict(float) for k in HOTSPOTS}
    seen: set[str] = set()
    with _client(180) as c:
        year = date.today().year
        base = None
        for v in (year - 2000, year - 2001):  # ged261 covers 1989-2025
            r = c.get(f"https://ucdp.uu.se/downloads/ged/ged{v}1-csv.zip")
            if r.status_code == 200:
                base = 2000 + v
                z = zipfile.ZipFile(io.BytesIO(r.content))
                with z.open(z.namelist()[0]) as f:
                    _count(io.TextIOWrapper(f, "utf-8"), out, seen, first_year)
                break
        for y in range(base or year - 1, year + 1):
            for m in range(1, 13):
                r = c.get(CANDIDATE.format(y=y - 2000, m=m))
                if r.status_code == 200 and r.text.startswith("id"):
                    _count(io.StringIO(r.text), out, seen, first_year)
    return _rounded(out)


def recent_deaths(months: int = 5) -> dict[str, dict[str, dict[str, float]]]:
    """month -> hotspot -> day -> killed, for the last months UCDP has released."""
    got = {}
    first = date.today().replace(day=1)
    with _client(90) as c:
        for _ in range(months):
            first = (first - timedelta(1)).replace(day=1)
            r = c.get(CANDIDATE.format(y=first.year - 2000, m=first.month))
            if r.status_code == 200 and r.text.startswith("id"):
                out: dict[str, dict[str, float]] = {k: defaultdict(float) for k in HOTSPOTS}
                _count(io.StringIO(r.text), out, set(), first.year)
                key = first.isoformat()[:7]
                got[key] = {k: {d: n for d, n in v.items() if d[:7] == key} for k, v in _rounded(out).items()}
    return got


# --------------------------------------------------------------------------- everything, once


def collect(start: date, end: date, workers: int = 4) -> dict:
    """Fetch every series; each part is kept on disk, so an interrupted run resumes."""
    RAW.mkdir(parents=True, exist_ok=True)

    def keep(name: str, fn):
        p = RAW / f"{name}.json"
        if p.exists():
            return json.loads(p.read_text())
        v = fn()
        p.write_text(json.dumps(v))
        return v

    span = f"{start}_{end}"
    with ThreadPoolExecutor(3) as pool:
        f_dead = pool.submit(keep, f"killed_{span}", lambda: deaths(start.year))
        f_ship = pool.submit(keep, f"ships_{span}", lambda: ships(start, end))

        def all_net() -> dict:
            with ThreadPoolExecutor(4) as p2:
                jobs = {(iso, y): p2.submit(outages, iso, max(date(y, 1, 1), start), min(date(y, 12, 31), end))
                        for iso in sorted({i for h in HOTSPOTS.values() for i in h.iso}) for y in range(start.year, end.year + 1)}  # fmt: skip
                got: dict[str, dict] = defaultdict(dict)
                for (iso, _), f in jobs.items():
                    got[iso].update(f.result())
            return got

        f_net = pool.submit(keep, f"net_{span}", all_net)
        data = {"dead": f_dead.result(), "ships": f_ship.result(), "net": f_net.result()}
    log("  deaths, ships and outages ready")
    data["jam"] = _by_day("jam", days(max(start, date(2022, 2, 14)), end), jam_day, workers)
    data["news"] = _by_day("news", days(start, end), news_day, workers)
    return data


def _by_day(name: str, todo: list[str], fn, workers: int) -> dict[str, dict]:
    """Run ``fn(day, client)`` for every day not on disk yet, appending as it goes."""
    done, got = RAW / f"{name}.jsonl", {}
    if done.exists():
        for ln in done.read_text().splitlines():
            d, v = json.loads(ln)
            got[d] = v
    need = [d for d in todo if d not in got]
    with _client(120) as c, ThreadPoolExecutor(workers) as pool, done.open("a") as f:

        def one(d: str):
            try:
                return d, fn(d, c)
            except (httpx.HTTPError, ValueError, zipfile.BadZipFile) as exc:
                log(f"  {name} {d}: {type(exc).__name__}")
                return d, None

        for i, (d, v) in enumerate(pool.map(one, need)):
            if v is not None:
                got[d] = v
                f.write(json.dumps([d, v]) + "\n")
            if i % 100 == 0:
                f.flush()
                log(f"  {name}: {i}/{len(need)}")
    return {d: got[d] for d in todo if d in got}
