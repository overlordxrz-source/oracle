"""Collectors for free, keyless global feeds. Each returns signals; none may crash the hub.

Politeness is part of the design: one honest user agent, intervals no faster than the
source updates, conditional work only, and exponential back-off (in ``hub``) on failure.

  usgs      earthquakes M4.5+ (and explosions), 1 min
  gdacs     UN/EU disaster alerts: cyclones, floods, quakes, volcanoes, 10 min
  eonet     NASA: volcanoes and storms with positions, 30 min
  firms     NASA VIIRS thermal detections, whole Earth, 30 min
  news      ~14 world, defence and shipping newsrooms (RSS headlines), 5 min
  gdelt     events coded from the world's news in 65 languages, 15 min
  ioda      country-level internet outages (Georgia Tech), 10 min
  gpsjam    GPS interference map from aircraft navigation accuracy, daily
  launches  orbital launches (The Space Devs), hourly
  swpc      NOAA space weather, 15 min
  mil       military aircraft broadcasting ADS-B, worldwide (adsb.lol / adsb.fi), 20 s
  ais       ships in the Baltic (Finnish Digitraffic, open data), 1 min
  sky       every airliner on Earth (OpenSky, anonymous quota), 15 min
"""

from __future__ import annotations

import csv
import io
import math
import re
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np

from ..config import CACHE_DIR, USER_AGENT
from ..gazetteer import distance_km, gazetteer, near
from . import text as T
from .model import Signal, now, sid

UTC = timezone.utc
HEADERS = {"User-Agent": USER_AGENT.replace("Oracle/0.1", "Oracle/0.5"), "Accept-Encoding": "gzip, deflate"}


def _get(url: str, timeout: float = 25, **kw) -> httpx.Response:
    r = httpx.get(url, headers=HEADERS, timeout=timeout, follow_redirects=True, **kw)
    r.raise_for_status()
    return r


def _iso(s: str) -> datetime:
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=UTC)


# --------------------------------------------------------------------------- physical sensors


def usgs() -> list[Signal]:
    out = []
    for f in _get("https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_week.geojson").json()["features"]:
        p, (lon, lat, depth) = f["properties"], f["geometry"]["coordinates"]
        mag, kind = p.get("mag") or 0, p.get("type") or "earthquake"
        natural = kind == "earthquake"
        if natural and mag < 4.5:
            continue
        if kind in ("quarry blast", "ice quake"):
            continue
        sev = float(np.clip((mag - 4.0) / 4.0, 0.05, 1)) * (0.75 if (depth or 0) > 100 else 1.0)
        if p.get("alert") in ("orange", "red"):
            sev = max(sev, 0.85)
        if not natural:  # explosions, nuclear tests, collapses
            sev = 1.0 if "nuclear" in kind else 0.75 if mag >= 4 else 0.45 if mag >= 3 else 0.15
        out.append(
            Signal(
                sid("usgs", f["id"]), "usgs", "quake", datetime.fromtimestamp(p["time"] / 1000, UTC), lat, lon,
                f"M{mag:.1f} {kind}, {p.get('place') or near(lat, lon)[0]}", sev, 0.99, 10 + 12 * max(mag - 4, 0) ** 1.6,
                p.get("url") or "", attrs={"mag": mag, "depth_km": depth, "tsunami": bool(p.get("tsunami")), "type": kind},
            )
        )  # fmt: skip
    return out


_GDACS = {"EQ": "quake", "TC": "storm", "FL": "flood", "VO": "volcano", "WF": "fire", "TS": "quake"}


def gdacs() -> list[Signal]:
    url = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH?eventlist=EQ;TC;FL;VO;WF&alertlevel=orange;red"
    out = []
    for f in _get(url).json().get("features") or []:
        p = f["properties"]
        kind = p.get("eventtype")
        if kind not in _GDACS or f["geometry"]["type"] != "Point":
            continue
        end = _iso(p.get("todate") or p["fromdate"])
        if now() - end > timedelta(days=4):
            continue
        lon, lat = f["geometry"]["coordinates"][:2]
        red = (p.get("alertlevel") or "").lower() == "red"
        detail = (p.get("severitydata") or {}).get("severitytext") or ""
        out.append(
            Signal(
                sid("gdacs", kind, p["eventid"]), "gdacs", _GDACS[kind], min(end, now()), lat, lon,
                f"{p.get('name') or kind} ({p.get('alertlevel')} alert)", 0.9 if red else 0.65, 0.95,
                {"TC": 250, "FL": 120, "WF": 40}.get(kind, 80), (p.get("url") or {}).get("report", ""),
                attrs={"detail": detail, "alert": p.get("alertlevel"), "since": p.get("fromdate")},
            )
        )  # fmt: skip
    return out


def eonet() -> list[Signal]:
    out = []
    d = _get("https://eonet.gsfc.nasa.gov/api/v3/events?status=open&category=volcanoes,severeStorms&limit=80").json()
    for e in d.get("events", []):
        g = e["geometry"][-1]
        if g["type"] != "Point":
            continue
        t, cat = _iso(g["date"]), e["categories"][0]["id"]
        if now() - t > timedelta(days=21 if cat == "volcanoes" else 3):
            continue
        lon, lat = g["coordinates"][:2]
        kts = g.get("magnitudeValue") if g.get("magnitudeUnit") == "kts" else None
        storm = cat == "severeStorms"
        out.append(
            Signal(
                sid("eonet", e["id"]), "eonet", "storm" if storm else "volcano", t, lat, lon,
                e["title"] + (f", {kts:.0f} kt winds" if kts else ""),
                float(np.clip((kts or 35) / 140, 0.25, 1)) if storm else 0.3, 0.95, 200 if storm else 15,
                (e.get("sources") or [{}])[0].get("url", ""), attrs={"wind_kt": kts, "track": [x["coordinates"] for x in e["geometry"][-30:]]},
            )
        )  # fmt: skip
    return out


# --------------------------------------------------------------------------- heat


class Heat:
    """VIIRS thermal detections with a memory, because most hot spots mean nothing.

    Gas flares, steelworks and volcanoes glow every night. Oracle keeps which ~1 km cells
    were hot on which of the last days, so it can tell "always hot" from "hot since
    yesterday". New heat beside a reported strike is corroboration; a flare is not.
    """

    CELL = 0.01
    DIR = CACHE_DIR / "live"

    def __init__(self) -> None:
        self.days: dict[str, set[int]] = {}  # YYYY-MM-DD -> cells hot that day
        self.pts = np.zeros((0, 4), np.float32)  # lat, lon, frp, unix time (last ~36 h)
        self._tree = None

    @classmethod
    def _cell(cls, lat, lon):
        return (
            np.floor((np.asarray(lat) + 90) / cls.CELL).astype(np.int64) * 36_001 + np.floor((np.asarray(lon) + 180) / cls.CELL)
        ).astype(np.int64)

    @staticmethod
    def parse(raw: bytes) -> tuple[np.ndarray, list[str]]:
        rows, days = [], []
        for r in csv.DictReader(io.StringIO(raw.decode("utf8", "replace"))):
            if r["confidence"] in ("low", "l"):
                continue
            t = datetime.strptime(r["acq_date"] + r["acq_time"].zfill(4), "%Y-%m-%d%H%M").replace(tzinfo=UTC)
            rows.append((float(r["latitude"]), float(r["longitude"]), float(r["frp"] or 0), t.timestamp()))
            days.append(r["acq_date"])
        return np.array(rows, np.float64).reshape(-1, 4), days

    def ingest(self, pts: np.ndarray, days: list[str]) -> None:
        cells = self._cell(pts[:, 0], pts[:, 1]) if len(pts) else []
        by = defaultdict(set)
        for c, d in zip(np.asarray(cells).tolist(), days, strict=True):
            by[d].add(c)
        for d, s in by.items():
            self.days.setdefault(d, set()).update(s)
        for d in sorted(self.days)[:-10]:
            del self.days[d]

    def days_hot(self, lat: float, lon: float, before: str) -> int:
        """On how many earlier days (of the last ~8) was this spot, or a neighbour, hot?"""
        base = int(self._cell(lat, lon))
        around = {base + dy * 36_001 + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1)}
        return sum(1 for d, s in self.days.items() if d < before and s & around)

    def near(self, lat: float, lon: float, km: float, since: datetime, until: datetime | None = None) -> list[dict]:
        """New heat (not hot on 2+ earlier days) within km, strongest first."""
        if self._tree is None:
            return []
        from ..gazetteer import _unit

        q = _unit(np.array([lat]), np.array([lon]))[0]
        idx = self._tree.query_ball_point(q, 2 * math.sin(min(km / 6371.0, 3) / 2))
        t0, t1 = since.timestamp(), (until or now()).timestamp()
        out = []
        for i in idx:
            la, lo, frp, t = self.pts[i]
            if not t0 <= t <= t1:
                continue
            day = datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%d")
            if self.days_hot(la, lo, day) >= 2:
                continue
            out.append({"lat": round(float(la), 4), "lon": round(float(lo), 4), "frp_mw": round(float(frp), 1),
                        "time": datetime.fromtimestamp(t, UTC).isoformat(timespec="minutes"), "km": round(distance_km(lat, lon, la, lo), 1)})  # fmt: skip
        return sorted(out, key=lambda h: -h["frp_mw"])

    @property
    def history_days(self) -> int:
        return len(self.days)


HEAT = Heat()
_FIRMS = "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_Global_{}.csv"


def firms() -> list[Signal]:
    from scipy.spatial import cKDTree

    from ..gazetteer import _unit

    if HEAT.history_days < 6:  # once per start: a week of memory, so flares are known from minute one
        try:
            HEAT.ingest(*HEAT.parse(_get(_FIRMS.format("7d"), timeout=120).content))
        except httpx.HTTPError:
            HEAT.ingest(*HEAT.parse(_get(_FIRMS.format("48h"), timeout=90).content))
    pts, days = HEAT.parse(_get(_FIRMS.format("24h"), timeout=60).content)
    HEAT.ingest(pts, days)
    HEAT.pts = pts
    HEAT._tree = cKDTree(_unit(pts[:, 0], pts[:, 1])) if len(pts) else None
    # Only exceptional fires become signals of their own (tens of thousands burn every day).
    out = []
    key = np.floor((pts[:, 0] + 90) / 0.15).astype(int) * 2400 + np.floor((pts[:, 1] + 180) / 0.15).astype(int)
    order = np.argsort(key)
    groups = np.split(order, np.nonzero(np.diff(key[order]))[0] + 1) if len(pts) else []
    big = sorted(groups, key=lambda g: -pts[g, 2].sum())[:60]
    for g in big:
        frp, n = float(pts[g, 2].sum()), len(g)
        w = pts[g, 2] + 1e-3
        lat, lon = float(np.average(pts[g, 0], weights=w)), float(np.average(pts[g, 1], weights=w))
        t = datetime.fromtimestamp(float(pts[g, 3].max()), UTC)
        old = HEAT.days_hot(float(pts[g[np.argmax(w)], 0]), float(pts[g[np.argmax(w)], 1]), t.strftime("%Y-%m-%d"))
        if frp < 1200 or old >= 4:
            continue
        where, country = near(round(lat, 2), round(lon, 2))
        out.append(
            Signal(
                sid("firms", round(lat, 1), round(lon, 1), t.date()), "firms", "fire", t, lat, lon,
                f"Large fire, {frp:,.0f} MW across {n} hot spots, {where}", float(np.clip(math.log10(frp / 400) / 2.2, 0.15, 0.7)),
                0.95, 12, "https://firms.modaps.eosdis.nasa.gov/map/", where, country, {"frp_mw": round(frp), "pixels": n},
            )
        )  # fmt: skip
    return out


# --------------------------------------------------------------------------- newsrooms

NEWS = {
    "BBC": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "Al Jazeera": "https://www.aljazeera.com/xml/rss/all.xml",
    "The Guardian": "https://www.theguardian.com/world/rss",
    "New York Times": "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
    "France 24": "https://www.france24.com/en/rss",
    "DW": "https://rss.dw.com/rdf/rss-en-world",
    "UN News": "https://news.un.org/feed/subscribe/en/news/all/rss.xml",
    "Kyiv Independent": "https://kyivindependent.com/news-archive/rss/",
    "gCaptain": "https://gcaptain.com/feed/",
    "Maritime Executive": "https://maritime-executive.com/articles.rss",
    "USNI News": "https://news.usni.org/feed",
    "Naval News": "https://www.navalnews.com/feed/",
    "The War Zone": "https://www.twz.com/feed",
    "Defense News": "https://www.defensenews.com/arc/outboundfeeds/rss/?outputType=xml",
}
_ITEM = re.compile(r"<(item|entry)[ >].*?</\1>", re.S)


def _tag(it: str, *names: str) -> str:
    for n in names:
        m = re.search(rf"<{n}(?:\s[^>]*)?>(.*?)</{n}>", it, re.S)
        if m:
            return T.clean(m.group(1))
    return ""


def _when(s: str) -> datetime | None:
    from email.utils import parsedate_to_datetime

    if not s:
        return None
    try:
        d = parsedate_to_datetime(s)
    except (TypeError, ValueError):
        try:
            d = _iso(s)
        except ValueError:
            return None
    return d if d.tzinfo else d.replace(tzinfo=UTC)


def parse_feed(xml: str, outlet: str) -> list[Signal]:
    g, out = gazetteer(), []
    for m in _ITEM.finditer(xml):
        it = m.group(0)
        title, summary = _tag(it, "title"), _tag(it, "description", "summary")[:500]
        link = _tag(it, "link") or (re.search(r'<link[^>]+href="([^"]+)"', it) or [None, ""])[1]
        t = _when(_tag(it, "pubDate", "dc:date", "published", "updated"))
        if not title or t is None or now() - t > timedelta(days=3) or t > now() + timedelta(hours=1):
            continue
        c = T.classify(title, summary)
        if not c:
            continue
        p = g.locate(title)
        if p is None or p.kind == "country":  # the summary often names the town
            q = g.locate(summary)
            if q and (p is None or (q.kind != "country" and q.country in ("", p.name))):
                p = q
        if p is None:
            continue
        out.append(
            Signal(
                sid("news", link or title), "news", c[0], t, p.lat, p.lon, title, c[1], 0.85, p.radius_km, link, p.label, p.country,
                {"outlet": outlet, "summary": summary[:240], "toll": T.toll(f"{title}. {summary}"), "place_kind": p.kind},
            )
        )  # fmt: skip
    return out


def news() -> list[Signal]:
    def one(kv):
        try:
            return parse_feed(_get(kv[1], timeout=20).text, kv[0])
        except Exception:  # noqa: BLE001 - one newsroom down is normal
            return []

    with ThreadPoolExecutor(7) as pool:
        got = list(pool.map(one, NEWS.items()))
    if not any(got):
        raise RuntimeError("no newsroom reachable")
    return [s for g in got for s in g]


# --------------------------------------------------------------------------- GDELT

GDELT = "https://data.gdeltproject.org/gdeltv2/"


def parse_gdelt(raw: bytes) -> list[Signal]:
    """CAMEO-coded events -> at most one signal per article, only where the headline agrees.

    GDELT's machine coding calls court cases "fights" and book reviews "military force".
    So the article's own headline (from its URL) must also read as conflict, unrest, a
    shipping incident or a disaster, and the location must be better than a country.
    """
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        rows = csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), encoding="utf8", errors="replace"), delimiter="\t")
        best: dict[str, list] = {}
        for r in rows:
            if len(r) < 61 or r[51] not in ("3", "4", "2", "5") or not r[56] or not r[57]:
                continue
            violent = r[29] == "4" and r[28] in ("18", "19", "20", "15", "17")
            protest = r[28] == "14"
            if not (violent or protest):
                continue
            url = r[60]
            if url not in best or int(r[31] or 0) > int(best[url][31] or 0):
                best[url] = r
    g, out = gazetteer(), []
    for url, r in best.items():
        title = T.slug_title(url)
        c = T.classify(title) if title else None
        if not c:
            continue
        lat, lon, place, radius = float(r[56]), float(r[57]), r[52], 15.0 if r[51] in ("3", "4") else 150.0
        # The headline's own place wins when it names one and GDELT put the event elsewhere.
        p = g.locate(title)
        if p and distance_km(lat, lon, p.lat, p.lon) > max(p.radius_km * 1.6, 60):
            if p.kind == "country" and p.name.lower() not in place.lower():
                continue  # the two disagree about the country: don't guess
            if p.kind != "country":
                lat, lon, place, radius = p.lat, p.lon, p.label, p.radius_km
        elif p and p.kind == "country" and g.is_capital(place.split(",")[0]):
            # "Drone strike in Iraq" pinned to Baghdad is GDELT's guess. Say Iraq and mean it.
            lat, lon, place, radius = p.lat, p.lon, p.name, p.radius_km
        elif p and p.kind in ("city", "base", "region"):
            lat, lon, place, radius = p.lat, p.lon, p.label, p.radius_km
        t = datetime.strptime(r[59], "%Y%m%d%H%M%S").replace(tzinfo=UTC)
        out.append(
            Signal(
                sid("gdelt", url), "gdelt", c[0], t, lat, lon, title[:160], c[1], 0.45, radius, url, place.split(",")[0],
                place.split(",")[-1].strip(), {"outlet": T.domain(url), "mentions": int(r[31] or 0), "toll": T.toll(title)},
            )
        )  # fmt: skip
    return out


def gdelt(back: int = 1, skip: int = 0) -> list[Signal]:
    """The latest 15-minute file, or ``back`` of them ending ``skip`` files ago (history)."""
    head = _get(GDELT + "lastupdate.txt").text.split()[2].rsplit("/", 1)[-1]
    t = datetime.strptime(head[:14], "%Y%m%d%H%M%S")
    names = [(t - timedelta(minutes=15 * i)).strftime("%Y%m%d%H%M%S") + ".export.CSV.zip" for i in range(skip, skip + back)]

    def one(n):
        try:
            return parse_gdelt(_get(GDELT + n, timeout=30).content)
        except Exception:  # noqa: BLE001 - files go missing now and then
            return []

    with ThreadPoolExecutor(6) as pool:
        got = list(pool.map(one, names))
    return [s for g in got for s in g]


# --------------------------------------------------------------------------- networks & navigation


def ioda() -> list[Signal]:
    t1 = int(now().timestamp())
    d = _get(
        f"https://api.ioda.inetintel.cc.gatech.edu/v2/outages/events?from={t1 - 129_600}&until={t1}&limit=200&entityType=country"
    ).json()
    events = [e for e in d.get("data") or [] if e["start"] > t1 - 172_800 and e["duration"] >= 900]  # older = drifting baseline
    # Sixty countries going dark in the same minute is a collector failing, not sixty outages.
    together: dict[tuple, set] = defaultdict(set)
    for e in events:
        together[(e["datasource"], e["start"] // 1800)].add(e["location"])
    by: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        if len(together[(e["datasource"], e["start"] // 1800)]) <= 6:
            by[e["location"].split("/")[-1]].append(e)
    g, out = gazetteer(), []
    for cc, es in by.items():
        kinds = {e["datasource"] for e in es}
        score = max(float(e["score"]) for e in es)
        # Telescope noise alone means little; routing (BGP) or active probing must agree.
        if not kinds & {"bgp", "ping-slash24"} or (len(kinds) == 1 and score < 2000):
            continue
        p = g.country_place(cc)
        if not p:
            continue
        last = max(es, key=lambda e: e["start"] + e["duration"])
        hours = last["duration"] / 3600
        out.append(
            Signal(
                sid("ioda", cc, last["start"]), "ioda", "outage", datetime.fromtimestamp(last["start"], UTC), p.lat, p.lon,
                f"Internet outage in {p.name} ({hours:.1f} h, seen by {' + '.join(sorted(kinds))})",
                float(np.clip(0.25 + 0.15 * len(kinds) + math.log10(max(score, 1)) / 25, 0.2, 0.8)), 0.8, 350,
                f"https://ioda.inetintel.cc.gatech.edu/country/{cc}", p.name, p.name, {"score": score, "datasources": sorted(kinds)},
            )
        )  # fmt: skip
    return out


JAM: dict = {"date": None, "cells": []}


def gpsjam() -> list[Signal]:
    """Yesterday's GPS interference map (gpsjam.org): hexes where aircraft lost accuracy."""
    import h3

    def load(d: str) -> list[dict]:
        got = []
        for r in csv.DictReader(io.StringIO(_get(f"https://gpsjam.org/data/{d}-h3_4.csv", timeout=60).text)):
            good, bad = int(r["count_good_aircraft"]), int(r["count_bad_aircraft"])
            share = (bad - 1) / max(good + bad, 1)  # one bad aircraft can just be a bad aircraft
            if bad >= 2 and share > 0.02:
                lat, lon = h3.cell_to_latlng(r["hex"])
                got.append(
                    {
                        "hex": r["hex"],
                        "lat": round(lat, 3),
                        "lon": round(lon, 3),
                        "bad": bad,
                        "good": good,
                        "share": round(share, 3),
                    }
                )
        return got

    dates = [ln.split(",")[0] for ln in _get("https://gpsjam.org/data/manifest.csv").text.strip().splitlines()]
    day = dates[-1]
    if JAM["date"] == day and JAM["cells"]:
        return JAM["signals"]
    cells = load(day)
    try:  # Kaliningrad is jammed every day. What matters is what wasn't jammed last week.
        usual = {c["hex"] for c in load(dates[-8]) if c["share"] > 0.06}
        usual |= {n for c in list(usual) for n in h3.grid_disk(c, 1)}
    except (httpx.HTTPError, IndexError):
        usual = set()
    JAM.update(date=day, cells=cells)
    # Contiguous strong hexes -> one signal per affected region.
    strong = {c["hex"]: c for c in cells if c["share"] > 0.1}
    t = _iso(day + "T12:00:00Z")
    out, seen = [], set()
    for h in strong:
        if h in seen:
            continue
        todo, blob = [h], []
        while todo:
            x = todo.pop()
            if x in seen or x not in strong:
                continue
            seen.add(x)
            blob.append(strong[x])
            todo += [n for n in h3.grid_disk(x, 2) if n in strong and n not in seen]
        if len(blob) < 4:
            continue
        n_bad = sum(c["bad"] for c in blob)
        fresh = sum(c["hex"] not in usual for c in blob) / len(blob) if usual else 0.5
        lat, lon = (
            float(np.average([c["lat"] for c in blob], weights=[c["bad"] for c in blob])),
            float(np.mean([c["lon"] for c in blob])),
        )
        where, country = near(round(lat, 1), round(lon, 1))
        out.append(
            Signal(
                sid("gpsjam", day, blob[0]["hex"]), "gpsjam", "jamming", t, lat, lon,
                f"{'New ' if fresh > 0.6 else ''}GPS interference, {n_bad} aircraft affected, {where}",
                float(np.clip(0.25 + math.log10(len(blob)) / 4, 0.2, 0.7)) * (0.4 + 0.6 * fresh), 0.85, 25 * math.sqrt(len(blob)),
                f"https://gpsjam.org/?date={day}", where, country, {"cells": len(blob), "aircraft": n_bad, "date": day, "new_share": round(fresh, 2), "surprise": round(0.1 + 0.8 * fresh, 2)},
            )
        )  # fmt: skip
    JAM["signals"] = out
    return out


def launches() -> list[Signal]:
    out = []
    d = _get("https://ll.thespacedevs.com/2.3.0/launches/upcoming/?limit=12&mode=normal").json()
    for r in d.get("results") or []:
        t, pad = _iso(r["net"]), r.get("pad") or {}
        if pad.get("latitude") is None or not timedelta(days=-1) < t - now() < timedelta(days=4):
            continue
        mission = r.get("mission") or {}
        kind = mission.get("type") or ""
        out.append(
            Signal(
                sid("launch", r["id"]), "launches", "launch", t, float(pad["latitude"]), float(pad["longitude"]),
                f"{r['name']} from {(pad.get('location') or {}).get('name') or pad.get('name')}",
                0.4 if re.search("Government|Secret|Military", kind) else 0.2, 0.9, 5, "", "", "",
                {"status": (r.get("status") or {}).get("abbrev"), "mission": kind, "detail": (mission.get("description") or "")[:240]},
            )
        )  # fmt: skip
    return out


SPACE: dict = {}


def swpc() -> list[Signal]:
    d = _get("https://services.swpc.noaa.gov/products/noaa-scales.json").json()["0"]
    lv = {k: int((d.get(k) or {}).get("Scale") or 0) for k in ("R", "S", "G")}
    SPACE.update(
        {"radio_blackout": lv["R"], "radiation": lv["S"], "geomagnetic": lv["G"], "time": f"{d['DateStamp']}T{d['TimeStamp']}Z"}
    )
    if max(lv.values()) < 3:
        return []
    t = _iso(f"{d['DateStamp']}T{d['TimeStamp']}+00:00")
    names = {"R": "radio blackout", "S": "radiation storm", "G": "geomagnetic storm"}
    k = max(lv, key=lambda x: lv[x])
    return [
        Signal(
            sid("swpc", d["DateStamp"], k, lv[k]),
            "swpc",
            "space",
            t,
            65.0,
            -100.0,
            f"{k}{lv[k]} {names[k]} in progress",
            0.2 * lv[k] - 0.1,
            0.99,
            3000,
            "https://www.swpc.noaa.gov/",
        )  # fmt: skip
    ]
