"""Things that move: military aircraft worldwide, ships, and airliners where you look.

Only what these vehicles broadcast themselves. Aircraft whose operators asked not to be
tracked (FAA LADD) or that use a privacy address (PIA) are dropped, not shown "anonymously":
those lists are mostly private jets, and Oracle doesn't follow private individuals.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import deque
from datetime import timezone

import httpx

from .feeds import _get

UTC = timezone.utc
PRIVATE_FLAGS = 4 | 8  # PIA, LADD

# ICAO type designator -> what it's for. The role is what makes a track informative.
ROLES: dict[str, str] = {}
for _role, _types in {
    "tanker": "K35R K35E KC10 KC46 K46 A332 MRTT A339 B762 KC2 IL78 VC10 KC30",
    "surveillance": "R135 RC35 E3TF E3CF E3 E7 E767 E737 E2 P8 P3 P3C U2 Q4 GLHK Q9 MQ9 Q1 E8 E6 GLF5 GLEX CL60 B350 BE20 B190 DH8C SW4 A50 IL20 ATL2 CN35 C295 GLF4 F900 E145 E390",
    "bomber": "B52 B1 B2 TU95 T160 T22M H6",
    "fighter": "F16 F15 F18 F18S F18H F35 F22 EUFI TYPH RFAL GRIF GR4 A10 SU27 SU30 SU34 SU35 MG29 MG31 J10 J15 J16 J20 F5 M2000 MIR2 AV8B HAR",
    "transport": "C17 C5 C5M C130 C30J A400 C160 A124 IL76 AN12 AN26 C27J A310 A330 KC39 Y20 C2 C141 B742 C40 B737 B738 A319 B763 B752 C32 T204 A321 P180 E135 E35L C208 B748 AT45 GA6C TBM7 TBM8 TBM9 C560 C680 LJ35 L410 PC12 D228 A35K E550",
    "helicopter": "H60 UH60 H47 CH47 H53 CH53 H64 AH64 V22 LYNX EH10 NH90 A139 AS32 AS65 PUMA H1 UH1 EC45 A119 A109 B412 S61 S92 B06 H500 TIGR A189 MI8 MI17 MI24 KA32 EC35 EC55 H135 H145 AS50 A169 B429 B407 R44 EC25 EC45 B505",
    "trainer": "T38 TEX2 T6 HAWK M339 HRON M346 PC21 PC9 PC7 T45 T1 L39 L159 TUCA G115 G120 SF26 E314 MB39 PC7T C172 DA40 DA42 T34 T34P K8 SB05 A29",
}.items():  # fmt: skip
    for _t in _types.split():
        ROLES.setdefault(_t, _role)
# Business-jet and turboprop airframes flown by militaries are as often transport as sensors.
AMBIGUOUS = {
    "GLF5",
    "GLF4",
    "GLEX",
    "CL60",
    "B350",
    "BE20",
    "B190",
    "DH8C",
    "SW4",
    "CN35",
    "C295",
    "F900",
    "E145",
    "E390",
    "A332",
    "A339",
    "B762",
}


def role_of(t: str | None, desc: str = "") -> str:
    t = (t or "").upper()
    if t in AMBIGUOUS:
        return "transport"
    if t in ROLES:
        return ROLES[t]
    d = desc.upper()
    for word, r in (
        ("TANKER", "tanker"),
        ("POSEIDON", "surveillance"),
        ("HAWKEYE", "surveillance"),
        ("GLOBEMASTER", "transport"),
        ("HELI", "helicopter"),
    ):
        if word in d:
            return r
    return "other"


class Track:
    __slots__ = ("id", "info", "trail", "seen")

    def __init__(self, tid: str) -> None:
        self.id, self.info, self.trail, self.seen = tid, {}, deque(maxlen=90), 0.0

    def add(self, t: float, lat: float, lon: float, info: dict) -> None:
        self.info, self.seen = info, t
        if not self.trail or (
            t - self.trail[-1][0] >= 25 and (abs(lat - self.trail[-1][1]) + abs(lon - self.trail[-1][2])) > 1e-4
        ):
            self.trail.append((t, round(lat, 4), round(lon, 4)))


class Movers:
    """Latest position plus a short trail for every moving thing, in memory."""

    def __init__(self, ttl_s: float = 900) -> None:
        self.tracks: dict[str, Track] = {}
        self.ttl = ttl_s
        self.lock = threading.Lock()

    def update(self, rows: list[dict]) -> None:
        with self.lock:
            for r in rows:
                self.tracks.setdefault(r["id"], Track(r["id"])).add(r["t"], r["lat"], r["lon"], r)
            cut = time.time() - self.ttl
            for k in [k for k, v in self.tracks.items() if v.seen < cut]:
                del self.tracks[k]

    def snapshot(self, trails: bool = False) -> list[dict]:
        with self.lock:
            out = []
            for v in self.tracks.values():
                d = dict(v.info)
                if trails and len(v.trail) > 1:
                    d["trail"] = [[lo, la] for _, la, lo in v.trail]
                out.append(d)
            return out

    def trails(self) -> list[tuple[dict, list[tuple[float, float, float]]]]:
        """(aircraft, [(unix time, lat, lon), ...]) for everything in view."""
        with self.lock:
            return [(dict(v.info), list(v.trail)) for v in self.tracks.values()]

    def get(self, tid: str) -> dict | None:
        with self.lock:
            v = self.tracks.get(tid)
            return {**v.info, "trail": [[lo, la, round(t)] for t, la, lo in v.trail]} if v else None

    def __len__(self) -> int:
        return len(self.tracks)


def _ac(a: dict, t: float, military: bool | None = None) -> dict | None:
    if "lat" not in a or (int(a.get("dbFlags") or 0) & PRIVATE_FLAGS):
        return None
    mil = bool(int(a.get("dbFlags") or 0) & 1) if military is None else military
    alt = a.get("alt_baro")
    ground = alt == "ground"
    return {
        "id": a["hex"].lstrip("~"),
        "call": (a.get("flight") or "").strip(),
        "type": a.get("t") or "",
        "desc": a.get("desc") or "",
        "role": role_of(a.get("t"), a.get("desc") or "") if mil else "civil",
        "mil": mil,
        "lat": a["lat"],
        "lon": a["lon"],
        "alt_ft": 0 if ground else (alt if isinstance(alt, (int, float)) else a.get("alt_geom")),
        "ground": ground,
        "kt": a.get("gs"),
        "track": a.get("track", a.get("true_heading")),
        "squawk": a.get("squawk") or "",
        "nac_p": a.get("nac_p"),
        "nic": a.get("nic"),
        "t": t - float(a.get("seen_pos") or 0),
    }


def military() -> list[dict]:
    """Aircraft flagged military in the ADS-B community databases, worldwide."""
    err: Exception | None = None
    rows: dict[str, dict] = {}
    for url in ("https://api.adsb.lol/v2/mil", "https://opendata.adsb.fi/api/v2/mil"):
        try:
            d = _get(url, timeout=15).json()
        except httpx.HTTPError as exc:
            err = exc
            continue
        for a in d.get("ac") or []:
            r = _ac(a, time.time(), True)
            if r and (r["id"] not in rows or r["t"] > rows[r["id"]]["t"]):
                rows[r["id"]] = r
    if not rows and err:
        raise err
    return list(rows.values())


_AIR_CACHE: dict[tuple, tuple[float, list[dict]]] = {}
_AIR_LOCK = threading.Lock()


def air_around(lat: float, lon: float, nm: float = 250, max_age: float = 9) -> list[dict]:
    """Every aircraft near a point right now (viewport queries; shared 9 s cache)."""
    nm = float(min(max(nm, 10), 250))
    key = (round(lat * 2) / 2, round(lon * 2) / 2, math.ceil(nm / 50) * 50)
    with _AIR_LOCK:
        hit = _AIR_CACHE.get(key)
        if hit and time.time() - hit[0] < max_age:
            return hit[1]
    out: list[dict] = []
    for url in (
        f"https://api.adsb.lol/v2/point/{key[0]}/{key[1]}/{key[2]}",
        f"https://opendata.adsb.fi/api/v3/lat/{key[0]}/lon/{key[1]}/dist/{key[2]}",
    ):
        try:
            d = _get(url, timeout=12).json()
            out = [r for a in d.get("ac") or [] if (r := _ac(a, time.time()))]
            break
        except httpx.HTTPError:
            continue
    with _AIR_LOCK:
        _AIR_CACHE[key] = (time.time(), out)
        for k in [k for k, v in _AIR_CACHE.items() if time.time() - v[0] > 120]:
            del _AIR_CACHE[k]
    return out


def emergencies() -> list[dict]:
    """Aircraft squawking 7500 (unlawful interference), 7600 (radio out) or 7700 (emergency)."""
    out = []
    for code in ("7500", "7600", "7700"):
        for a in _get(f"https://api.adsb.lol/v2/sqk/{code}", timeout=12).json().get("ac") or []:
            r = _ac(a, time.time())
            if r and not r["ground"]:
                out.append(r)
    return out


def opensky() -> list[dict]:
    """A snapshot of every aircraft OpenSky hears (~10,000). 4 of the 400 free daily credits."""
    d = _get("https://opensky-network.org/api/states/all", timeout=30).json()
    t = float(d.get("time") or time.time())
    out = []
    for s in d.get("states") or []:
        if s[5] is None or s[8]:
            continue
        out.append(
            {"id": s[0], "call": (s[1] or "").strip(), "type": "", "desc": "", "role": "civil", "mil": False, "lat": s[6], "lon": s[5],
             "alt_ft": round((s[7] or s[13] or 0) * 3.281), "ground": False, "kt": round((s[9] or 0) * 1.944), "track": s[10],
             "squawk": s[14] or "", "nac_p": None, "nic": None, "t": float(s[3] or t)}
        )  # fmt: skip
    return out


# --------------------------------------------------------------------------- ships

_SHIPTYPE = {3: "special", 4: "high-speed", 5: "special", 6: "passenger", 7: "cargo", 8: "tanker", 9: "other"}
_VESSELS: dict[int, dict] = {}
_VESSELS_AT = 0.0


def ship_type(code: int | None) -> str:
    c = int(code or 0)
    return "fishing" if c == 30 else "tug" if c in (31, 32, 52) else "military" if c == 35 else _SHIPTYPE.get(c // 10, "other")


def digitraffic() -> list[dict]:
    """Ships in the northern Baltic and Gulf of Finland (Fintraffic, CC BY 4.0)."""
    global _VESSELS, _VESSELS_AT
    base = "https://meri.digitraffic.fi/api/ais/v1/"
    if time.time() - _VESSELS_AT > 900:
        _VESSELS = {v["mmsi"]: v for v in _get(base + "vessels", timeout=30).json()}
        _VESSELS_AT = time.time()
    out = []
    for f in _get(base + "locations", timeout=30).json()["features"]:
        p, (lon, lat) = f["properties"], f["geometry"]["coordinates"]
        t = p.get("timestampExternal", 0) / 1000
        if time.time() - t > 3600 or not (-90 <= lat <= 90):
            continue
        v = _VESSELS.get(p["mmsi"], {})
        out.append(
            ship_row(
                p["mmsi"],
                lat,
                lon,
                p.get("sog"),
                p.get("cog"),
                t,
                v.get("name"),
                v.get("shipType"),
                v.get("destination"),
                p.get("navStat"),
                (v.get("referencePointA") or 0) + (v.get("referencePointB") or 0),
            )
        )
    return out


def ship_row(mmsi, lat, lon, sog, cog, t, name="", code=0, dest="", nav=None, length=None) -> dict:
    return {
        "id": str(mmsi), "name": (name or "").strip(), "kind": ship_type(code), "lat": lat, "lon": lon,
        "kt": sog if sog is not None and sog < 102 else None, "track": cog if cog is not None and cog < 360 else None,
        "dest": re.sub(r"\s+", " ", (dest or "").strip()), "anchored": nav in (1, 5), "t": t, "length_m": length or None,
    }  # fmt: skip


def aisstream(key: str, sink, stop: threading.Event, boxes: list | None = None) -> None:
    """Ships worldwide from aisstream.io (free key). Runs until ``stop``; reconnects."""
    import json

    from websockets.sync.client import connect

    sub = json.dumps(
        {
            "APIKey": key,
            "BoundingBoxes": boxes or [[[-90, -180], [90, 180]]],
            "FilterMessageTypes": ["PositionReport", "ShipStaticData"],
        }
    )
    names: dict[int, tuple] = {}
    wait = 2.0
    while not stop.is_set():
        try:
            with connect("wss://stream.aisstream.io/v0/stream", open_timeout=20) as ws:
                ws.send(sub)
                wait, batch, last = 2.0, [], time.time()
                while not stop.is_set():
                    m = json.loads(ws.recv(timeout=60))
                    if "error" in m:
                        raise RuntimeError(m["error"])
                    meta, body = m.get("MetaData") or {}, m.get("Message") or {}
                    mmsi = meta.get("MMSI")
                    if "ShipStaticData" in body:
                        s = body["ShipStaticData"]
                        d = s.get("Dimension") or {}
                        names[mmsi] = (s.get("Type"), s.get("Destination"), (d.get("A") or 0) + (d.get("B") or 0))
                    elif "PositionReport" in body:
                        p = body["PositionReport"]
                        code, dest, length = names.get(mmsi, (0, "", None))
                        batch.append(
                            ship_row(
                                mmsi,
                                p["Latitude"],
                                p["Longitude"],
                                p.get("Sog"),
                                p.get("Cog"),
                                time.time(),
                                meta.get("ShipName"),
                                code,
                                dest,
                                p.get("NavigationalStatus"),
                                length,
                            )
                        )
                    if batch and time.time() - last > 2:
                        sink(batch)
                        batch, last = [], time.time()
        except Exception as exc:  # noqa: BLE001 - keep reconnecting
            sink([], error=f"{type(exc).__name__}: {exc}")
            stop.wait(wait)
            wait = min(wait * 2, 300)


# --------------------------------------------------------------------------- behaviour


def orbiting(trail: list[tuple[float, float, float]] | deque) -> dict | None:
    """Is this aircraft holding a racetrack or orbit? Tankers and sensors do; travellers don't."""
    from ..gazetteer import distance_km

    pts = list(trail)
    if len(pts) < 12 or pts[-1][0] - pts[0][0] < 1200:
        return None
    path = sum(distance_km(a[1], a[2], b[1], b[2]) for a, b in zip(pts, pts[1:], strict=False))
    lat, lon = sum(p[1] for p in pts) / len(pts), sum(p[2] for p in pts) / len(pts)
    reach = max(distance_km(lat, lon, p[1], p[2]) for p in pts)
    if path < 80 or reach < 4 or reach > 160 or path / max(2 * reach, 1) < 1.9:
        return None
    return {
        "lat": round(lat, 3),
        "lon": round(lon, 3),
        "radius_km": round(reach),
        "minutes": round((pts[-1][0] - pts[0][0]) / 60),
    }
