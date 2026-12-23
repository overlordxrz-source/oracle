"""Offline gazetteer: names <-> places, without asking a geocoding service every time.

GeoNames cities (pop >= 15,000, CC BY 4.0, ~3 MB, downloaded once) plus a hand-made list
of the places intelligence questions are actually about and that city lists get wrong:
seas, straits, contested regions, anchorages and naval bases. Three jobs:

  near(lat, lon)     "34 km NE of Kharkiv, Ukraine" for any coordinate
  find(name)         best match for a place name, regions first
  geoparse(text)     every place a headline mentions, most specific first
"""

from __future__ import annotations

import functools
import io
import math
import re
import threading
import unicodedata
import zipfile
from dataclasses import dataclass

import numpy as np

from .config import CACHE_DIR
from .http import client, log

GEO_DIR = CACHE_DIR / "geonames"
CITIES_URL = "https://download.geonames.org/export/dump/cities15000.zip"
COUNTRIES_URL = "https://download.geonames.org/export/dump/countryInfo.txt"
_lock = threading.Lock()


@dataclass(frozen=True)
class Place:
    name: str
    lat: float
    lon: float
    kind: str  # region | sea | strait | base | city | country
    radius_km: float
    country: str = ""
    role: str = ""  # in a headline: "at" (where), "actor" (who did it), "" (just mentioned)

    @property
    def label(self) -> str:
        return f"{self.name}, {self.country}" if self.country and self.country != self.name else self.name


# name: (lat, lon, kind, radius_km). Radii say how vague the name is, and travel with it.
REGIONS: dict[str, tuple[float, float, str, float]] = {
    "Strait of Hormuz": (26.57, 56.45, "strait", 60),
    "Persian Gulf": (26.8, 51.8, "sea", 350),
    "Arabian Gulf": (26.8, 51.8, "sea", 350),
    "Gulf of Oman": (24.6, 58.9, "sea", 220),
    "Arabian Sea": (17.5, 64.0, "sea", 900),
    "Gulf of Aden": (12.4, 47.5, "sea", 350),
    "Bab el-Mandeb": (12.58, 43.38, "strait", 50),
    "Bab al-Mandab": (12.58, 43.38, "strait", 50),
    "Red Sea": (20.0, 38.5, "sea", 700),
    "Suez Canal": (30.6, 32.33, "strait", 80),
    "Eastern Mediterranean": (34.0, 31.5, "sea", 450),
    "Mediterranean Sea": (36.0, 17.0, "sea", 1500),
    "Mediterranean": (36.0, 17.0, "sea", 1500),
    "Adriatic Sea": (43.0, 15.5, "sea", 350),
    "Aegean Sea": (38.5, 25.2, "sea", 280),
    "Black Sea": (43.4, 34.3, "sea", 480),
    "Sea of Azov": (46.1, 36.6, "sea", 140),
    "Kerch Strait": (45.3, 36.55, "strait", 25),
    "Bosphorus": (41.1, 29.06, "strait", 20),
    "Baltic Sea": (57.5, 19.5, "sea", 500),
    "Gulf of Finland": (59.85, 26.0, "sea", 180),
    "North Sea": (56.0, 3.5, "sea", 450),
    "Norwegian Sea": (67.5, 4.0, "sea", 700),
    "Barents Sea": (74.0, 37.0, "sea", 700),
    "English Channel": (50.2, -1.0, "strait", 230),
    "Strait of Gibraltar": (35.96, -5.5, "strait", 40),
    "GIUK Gap": (62.5, -14.0, "sea", 700),
    "Taiwan Strait": (24.5, 119.5, "strait", 200),
    "South China Sea": (13.5, 114.5, "sea", 950),
    "East China Sea": (28.5, 125.0, "sea", 500),
    "Yellow Sea": (35.5, 123.0, "sea", 380),
    "Bohai Sea": (38.7, 119.7, "sea", 200),
    "Philippine Sea": (18.5, 131.0, "sea", 1100),
    "Sea of Japan": (39.8, 134.8, "sea", 600),
    "Luzon Strait": (20.5, 121.4, "strait", 180),
    "Scarborough Shoal": (15.15, 117.76, "region", 40),
    "Second Thomas Shoal": (9.75, 115.87, "region", 30),
    "Spratly Islands": (9.5, 113.5, "region", 320),
    "Paracel Islands": (16.5, 111.9, "region", 130),
    "Senkaku Islands": (25.75, 123.5, "region", 50),
    "Strait of Malacca": (3.2, 100.6, "strait", 330),
    "Malacca Strait": (3.2, 100.6, "strait", 330),
    "Singapore Strait": (1.2, 103.85, "strait", 45),
    "Bay of Bengal": (14.0, 88.0, "sea", 850),
    "Andaman Sea": (10.5, 96.0, "sea", 480),
    "Indian Ocean": (-10.0, 76.0, "sea", 3000),
    "Coral Sea": (-17.0, 154.0, "sea", 900),
    "Caribbean Sea": (15.0, -74.0, "sea", 1100),
    "Caribbean": (15.0, -74.0, "sea", 1100),
    "Gulf of Mexico": (25.0, -90.0, "sea", 750),
    "Eastern Pacific": (8.0, -100.0, "sea", 2200),
    "Western Atlantic": (33.0, -70.0, "sea", 1000),
    "Atlantic Ocean": (32.0, -45.0, "sea", 3000),
    "Atlantic": (32.0, -45.0, "sea", 3000),
    "Pacific Ocean": (10.0, -160.0, "sea", 5000),
    "Pacific": (10.0, -160.0, "sea", 5000),
    "Bering Sea": (58.0, -178.0, "sea", 900),
    "Gulf of Guinea": (2.5, 5.0, "sea", 650),
    "Panama Canal": (9.1, -79.7, "strait", 45),
    "Gaza Strip": (31.42, 34.37, "region", 22),
    "Gaza": (31.42, 34.37, "region", 22),
    "Rafah": (31.29, 34.25, "region", 8),
    "Khan Younis": (31.35, 34.30, "region", 8),
    "West Bank": (32.0, 35.25, "region", 60),
    "Golan Heights": (33.0, 35.8, "region", 35),
    "Southern Lebanon": (33.3, 35.4, "region", 40),
    "Donbas": (48.3, 38.0, "region", 130),
    "Donbass": (48.3, 38.0, "region", 130),
    "Crimea": (45.2, 34.4, "region", 130),
    "Kursk Oblast": (51.7, 36.2, "region", 120),
    "Belgorod Oblast": (50.7, 37.5, "region", 110),
    "Transnistria": (47.0, 29.5, "region", 80),
    "Kaliningrad": (54.71, 20.51, "region", 70),
    "Nagorno-Karabakh": (39.8, 46.75, "region", 70),
    "Kashmir": (34.0, 75.0, "region", 180),
    "Line of Control": (34.0, 74.3, "region", 180),
    "Balochistan": (28.5, 65.5, "region", 330),
    "Khyber Pakhtunkhwa": (34.0, 71.3, "region", 200),
    "Xinjiang": (41.5, 85.5, "region", 750),
    "Tibet": (31.0, 88.0, "region", 700),
    "Kurdistan": (36.4, 44.4, "region", 170),
    "Darfur": (13.5, 24.5, "region", 330),
    "Tigray": (13.9, 38.9, "region", 150),
    "Sahel": (15.5, 1.0, "region", 1200),
    "Puntland": (9.0, 49.5, "region", 280),
    "Somaliland": (9.8, 46.0, "region", 260),
    "North Kivu": (-0.8, 29.0, "region", 150),
    "Cabo Delgado": (-12.3, 39.6, "region", 180),
    "Rakhine": (20.1, 93.6, "region", 180),
    "Mindanao": (7.7, 125.0, "region", 260),
    "Demilitarized Zone": (38.0, 127.0, "region", 110),
    "DMZ": (38.0, 127.0, "region", 110),
    "Diego Garcia": (-7.31, 72.41, "base", 20),
    "Guam": (13.45, 144.78, "base", 35),
    "Okinawa": (26.5, 127.9, "region", 70),
    "Yokosuka": (35.29, 139.665, "base", 6),
    "Sasebo": (33.16, 129.71, "base", 8),
    "Pearl Harbor": (21.355, -157.955, "base", 6),
    "Naval Station Norfolk": (36.946, -76.325, "base", 5),
    "San Diego": (32.70, -117.16, "base", 12),
    "Bremerton": (47.558, -122.64, "base", 6),
    "Mayport": (30.39, -81.41, "base", 5),
    "Rota": (36.62, -6.33, "base", 6),
    "Souda Bay": (35.49, 24.15, "base", 10),
    "Djibouti": (11.6, 43.14, "base", 25),
    "Bandar Abbas": (27.14, 56.20, "base", 15),
    "Sevastopol": (44.617, 33.53, "base", 15),
    "Tartus": (34.905, 35.87, "base", 8),
    "Natanz": (33.72, 51.73, "region", 10),
    "Fordow": (34.88, 50.99, "region", 8),
    "Zaporizhzhia Nuclear Power Plant": (47.51, 34.585, "region", 6),
    "Fujairah anchorage": (25.22, 56.47, "region", 22),
    # Archipelagos and territories whose capital hides them.
    "Greenland": (68.0, -42.0, "region", 1000),
    "Svalbard": (78.6, 16.5, "region", 220),
    "Hawaii": (20.6, -157.3, "region", 330),
    "Alaska": (63.5, -152.0, "region", 900),
}
_ALIASES = {
    "Black Sea coast": "Black Sea",
    "Sea of Oman": "Gulf of Oman",
    "Hormuz": "Strait of Hormuz",
    "Crimean Bridge": "Kerch Strait",
    "Kerch Bridge": "Kerch Strait",
    "Crimean": "Crimea",
    "Gulf of America": "Gulf of Mexico",
    "Norfolk Naval Station": "Naval Station Norfolk",
    "Kaliningrad Oblast": "Kaliningrad",
}
# Extra ways news text names a country. Demonyms matter: "Ukrainian drones hit...".
_COUNTRY_WORDS = {
    "US": "US", "U.S.": "US", "United States": "US", "America": "US", "UK": "GB", "Britain": "GB", "England": "GB", "Scotland": "GB",
    "Russian": "RU", "Ukrainian": "UA", "Israeli": "IL", "Iranian": "IR", "Iraqi": "IQ", "Syrian": "SY", "Lebanese": "LB", "Yemeni": "YE",
    "Houthi": "YE", "Houthis": "YE", "Hezbollah": "LB", "Turkish": "TR", "Türkiye": "TR", "Saudi": "SA", "Afghan": "AF", "Pakistani": "PK",
    "Indian": "IN", "Chinese": "CN", "Taiwanese": "TW", "Japanese": "JP", "North Korea": "KP", "North Korean": "KP", "South Korea": "KR",
    "South Korean": "KR", "Philippine": "PH", "Filipino": "PH", "Vietnamese": "VN", "Myanmar": "MM", "Burma": "MM", "Sudanese": "SD",
    "South Sudan": "SS", "Ethiopian": "ET", "Eritrean": "ER", "Somali": "SO", "Kenyan": "KE", "Nigerian": "NG", "Malian": "ML", "Libyan": "LY",
    "Egyptian": "EG", "Congolese": "CD", "DR Congo": "CD", "DRC": "CD", "Venezuelan": "VE", "Colombian": "CO", "Haitian": "HT", "Mexican": "MX",
    "Cuban": "CU", "Polish": "PL", "German": "DE", "French": "FR", "Finnish": "FI", "Swedish": "SE", "Norwegian": "NO", "Danish": "DK",
    "Estonian": "EE", "Latvian": "LV", "Lithuanian": "LT", "Romanian": "RO", "Moldovan": "MD", "Belarusian": "BY", "Armenian": "AM",
    "Azerbaijani": "AZ", "Serbian": "RS", "Greek": "GR", "UAE": "AE", "Emirati": "AE", "Qatari": "QA", "Ivory Coast": "CI",
    "Czech Republic": "CZ", "Palestinian": "PS", "Palestine": "PS", "Kremlin": "RU", "Taliban": "AF", "IDF": "IL", "Tehran": "IR",
}  # fmt: skip
# City names that are mostly something else in headlines.
_STOP = {
    "Of", "The", "Nice", "Reading", "Bath", "Mobile", "Orange", "Independence", "Victoria", "Santiago", "Same", "Most", "Man", "Central",
    "March", "Police", "President", "Union", "Hope", "Moore", "Lincoln", "Jackson", "Trump", "Washington", "Christmas", "Santa", "San",
    "Liberty", "Along", "Date", "Enterprise", "Eagle", "Bush", "Truman", "Roosevelt", "Ford", "Marshall", "Hamilton", "Wellington", "Bay",
    "Sale", "Split", "Home", "Male", "Bar", "Our", "Can", "Ho", "Un", "As", "Are", "Is", "In", "At", "Sur", "Laura", "Darwin", "Florence",
    "Charlotte", "Paris", "Alexandria", "George", "Eisenhower", "Lawrence", "Leon", "Kent", "Nelson", "Warren", "Douglas", "Milton",
    "Carson", "Clinton", "Dover", "Asia", "Europe", "Africa", "General", "West", "East", "North", "South", "Navy", "Army", "Barking",
    "Air", "Force", "Friday", "Sunday", "Monday", "Media", "Time", "Times", "New", "Los", "Las", "Saint", "Gold", "Young", "Sandy",
    "Bam", "Tours", "Best", "Opposition", "Mission", "Progress", "Battle", "Imperial", "Commerce", "Union City", "Pilot", "Sparks",
}  # fmt: skip


def _fetch(url: str, name: str):
    path = GEO_DIR / name
    if not path.exists():
        GEO_DIR.mkdir(parents=True, exist_ok=True)
        log(f"downloading gazetteer {name} (once)...")
        with client() as c:
            r = c.get(url, timeout=120)
            r.raise_for_status()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.rename(path)
    return path


PROVINCES_URL = "https://download.geonames.org/export/dump/admin1CodesASCII.txt"
_PROVINCE_WORD = re.compile(
    r"\b(?:state|province|oblast[’']?|region|governorate|prefecture|wilaya(?:t)? de?|wilayat|department|district|county|division|"
    r"federal|republic of|autonomous|voivodeship|canton of|provincia de|departamento de|sheng|shi|municipality|kray|krai|[’'])\b",
    re.I,
)
# Provinces whose names are ordinary English words; believed only if their country is named too.
_PLAIN_WORDS = {
    "central", "northern", "southern", "eastern", "western", "north", "south", "east", "west", "centre", "center", "plateau", "rivers", "delta",
    "capital", "union", "victoria", "north west", "north east", "south east", "south west", "coast", "upper", "lower", "highlands", "islands",
    "lakes", "unity", "warrap", "cross river", "santa cruz", "san juan", "florida", "para", "maine", "amazonas", "bolivar", "independencia",
    "national", "metro", "pool", "savannah", "savannas", "woodlands", "saint george", "saint john", "saint mary", "saint paul", "hope",
    "midlands", "gold", "bengal", "nord", "limon", "male", "north central", "northwest", "northeast", "southeast", "southwest", "washington",
}  # fmt: skip


class Gazetteer:
    def __init__(self) -> None:
        self.countries: dict[str, str] = {}  # cc -> name
        self.names: list[str] = []
        self.cc: list[str] = []
        self.lat = self.lon = self.pop = np.zeros(0)
        self.by_name: dict[str, list[int]] = {}
        self.capital: dict[str, int] = {}
        self.provinces: dict[str, list[Place]] = {}  # "borno" -> [Borno, Nigeria]
        self._prov_cc: dict[int, str] = {}
        try:
            self._load()
        except Exception as exc:  # noqa: BLE001 - regions still work without the download
            log(f"  gazetteer: cities unavailable ({type(exc).__name__}); using built-in regions only")
        self._tree = None
        if self.names:
            from scipy.spatial import cKDTree

            self._tree = cKDTree(_unit(self.lat, self.lon))
        self._country_lookup = {v.lower(): k for k, v in self.countries.items()}
        self._country_lookup |= {k.lower(): v for k, v in _COUNTRY_WORDS.items()}
        self._regions = {k.lower(): k for k in REGIONS} | {k.lower(): v for k, v in _ALIASES.items()}

    def _load(self) -> None:
        for line in _fetch(COUNTRIES_URL, "countryInfo.txt").read_text(encoding="utf8").splitlines():
            if line and not line.startswith("#"):
                f = line.split("\t")
                self.countries[f[0]] = f[4]
        with zipfile.ZipFile(_fetch(CITIES_URL, "cities15000.zip")) as z:
            text = io.TextIOWrapper(z.open("cities15000.txt"), encoding="utf8").read()
        lat, lon, pop = [], [], []
        within: dict[str, list[tuple[float, float, int]]] = {}
        for line in text.splitlines():
            f = line.split("\t")
            within.setdefault(f"{f[8]}.{f[10]}", []).append((float(f[4]), float(f[5]), int(f[14] or 0)))
            if f[7] == "PPLX":  # a district of a city: "Saltivka" would shadow Kharkiv
                continue
            i = len(self.names)
            self.names.append(f[1])
            self.cc.append(f[8])
            lat.append(float(f[4]))
            lon.append(float(f[5]))
            pop.append(int(f[14] or 0))
            for key in {f[1].lower(), f[2].lower(), _ascii(f[1]).lower()}:
                self.by_name.setdefault(key, []).append(i)
            if f[7] == "PPLC":
                self.capital[f[8]] = i
            # Well-known alternate spellings of large cities (Kyiv/Kiev, Odesa/Odessa...).
            if pop[-1] >= 300_000:
                for alt in f[3].split(","):
                    # No multi-word alternates: Casablanca is also listed as "White House".
                    if alt.isascii() and len(alt) >= 4 and alt[0].isupper() and " " not in alt:
                        self.by_name.setdefault(alt.lower(), []).append(i)
        self.lat, self.lon, self.pop = np.array(lat), np.array(lon), np.array(pop)
        try:
            self._load_provinces(within)
        except Exception as exc:  # noqa: BLE001 - nice to have
            log(f"  gazetteer: provinces unavailable ({type(exc).__name__})")
        flagged = set(self.capital)
        for i, cc in enumerate(self.cc):  # disputed capitals aren't flagged: use the largest city
            if cc not in flagged and (cc not in self.capital or pop[i] > pop[self.capital[cc]]):
                self.capital[cc] = i

    def _load_provinces(self, within: dict) -> None:
        """States and provinces. News says "in Borno" far more often than it names the village.

        GeoNames gives them no coordinates, so each sits at the centre of its own cities.
        """
        for line in _fetch(PROVINCES_URL, "admin1CodesASCII.txt").read_text(encoding="utf8").splitlines():
            code, name, plain, _ = line.split("\t")
            pts = within.get(code)
            if not pts:
                continue
            a = np.array(pts, float)
            w = np.sqrt(a[:, 2] + 1)
            la, lo = float(np.average(a[:, 0], weights=w)), float(np.average(a[:, 1], weights=w))
            r = float(np.clip(max(distance_km(la, lo, x, y) for x, y, _ in pts), 40, 250))
            cc = code.split(".")[0]
            short = _PROVINCE_WORD.sub("", name).strip()
            q = Place(short, la, lo, "region", r, self.countries.get(cc, ""))
            self._prov_cc[id(q)] = cc
            for key in {short.lower(), _PROVINCE_WORD.sub("", plain).strip().lower()}:
                if len(key) >= 4:
                    self.provinces.setdefault(key, []).append(q)

    def province(self, phrase: str, ccs: set[str]) -> Place | None:
        qs = self.provinces.get(phrase.lower(), [])
        inside = [q for q in qs if self._prov_cc[id(q)] in ccs]
        if inside:
            return inside[0]
        return qs[0] if len(qs) == 1 and phrase.lower() not in _PLAIN_WORDS else None

    # ---------------------------------------------------------------- lookups
    def near(self, lat: float, lon: float) -> tuple[str, str]:
        """-> ("34 km NE of Kharkiv, Ukraine", country name)."""
        sea = self.water_body(lat, lon)
        if self._tree is None:
            return (sea or f"{lat:.2f}, {lon:.2f}"), ""
        d, idx = self._tree.query(_unit(np.array([lat]), np.array([lon]))[0], k=12)
        km = 2 * 6371.0 * np.arcsin(np.clip(d / 2, 0, 1))
        # Prefer a sizeable city that's nearly as close: "Kharkiv" beats an unknown suburb.
        k = int(np.argmin(km + 25.0 * (self.pop[idx] < 100_000)))
        i, dist = int(idx[k]), float(km[k])
        country = self.countries.get(self.cc[i], self.cc[i])
        if sea and dist > 120:
            return sea, ""
        if dist < 8:
            return f"{self.names[i]}, {country}", country
        b = _bearing(self.lat[i], self.lon[i], lat, lon)
        return f"{dist:.0f} km {_compass(b)} of {self.names[i]}, {country}", country

    @staticmethod
    def water_body(lat: float, lon: float) -> str | None:
        """Smallest named sea or strait whose circle covers the point (approximate)."""
        best = None
        for name, (la, lo, kind, r) in REGIONS.items():
            if kind in ("sea", "strait") and distance_km(lat, lon, la, lo) <= r and (best is None or r < best[1]):
                best = (name, r)
        return best[0] if best else None

    @staticmethod
    def _role(words: list, i: int, n: int, phrase: str, text: str) -> str:
        prev = words[i - 1][0].lower().rstrip(".") if i else ""
        if prev in ("the", "southern", "northern", "eastern", "western", "central", "occupied", "city", "region") and i > 1:
            prev = words[i - 2][0].lower().rstrip(".")
        nxt = words[i + n][0].lower() if i + n < len(words) else ""
        end = words[i + n - 1][1] + len(words[i + n - 1][0])
        possessive = words[i + n - 1][0].endswith(("'s", "’s"))
        if _is_demonym(phrase) or (nxt in _ACTS and prev not in _PREP and text[end : end + 1] == " " and not possessive):
            return "actor"
        return "at" if prev in _PREP else ""

    def country_place(self, cc: str) -> Place | None:
        i = self.capital.get(cc)
        if i is None:
            return None
        n = self.countries.get(cc, cc)
        return Place(n, float(self.lat[i]), float(self.lon[i]), "country", 400, n)

    def is_capital(self, name: str) -> bool:
        ids = self.by_name.get(name.strip().lower(), [])
        return any(self.capital.get(self.cc[i]) == i for i in ids)

    def find(self, name: str, cc: str | None = None, min_pop: int = 0) -> Place | None:
        key = name.strip().lower()
        if key in self._regions:
            n = self._regions[key]
            la, lo, kind, r = REGIONS[n]
            return Place(n, la, lo, kind, r)
        if key in self._country_lookup:
            return self.country_place(self._country_lookup[key])
        ids = [i for i in self.by_name.get(key, []) if self.pop[i] >= min_pop and (cc is None or self.cc[i] == cc)]
        if not ids:
            return None
        i = max(ids, key=lambda j: self.pop[j])
        r = 5 + min(25.0, math.sqrt(max(float(self.pop[i]), 1)) / 80)
        return Place(self.names[i], float(self.lat[i]), float(self.lon[i]), "city", r, self.countries.get(self.cc[i], ""))

    def locate(self, text: str) -> Place | None:
        """The single place a headline says something happened *at*, or None.

        "Russian strikes kill 10 in Ukraine" is about Ukraine, not Russia: demonyms and
        the subject of an attacking verb are who did it, not where.
        """
        every = self.geoparse(text, limit=8)
        ps = [p for p in every if p.role != "actor"]
        if not ps:  # "Houthis and Yemen government trade blame": the only country named
            names = {p.country or p.name for p in every}
            return every[0] if len(names) == 1 else None
        at = [p for p in ps if p.role == "at"]
        return (at or ps)[0]

    def geoparse(self, text: str, limit: int = 4) -> list[Place]:
        """Places mentioned in English news text, most specific first.

        A city only counts if it's large, or if its country is named in the same text:
        that is what stops "Orange", "Reading" and people's surnames becoming places.
        """
        from dataclasses import replace

        found: dict[str, Place] = {}
        words = [(m.group(0), m.start()) for m in re.finditer(r"[A-Za-zÀ-ž][\w'’.À-ž]*", text)]
        ccs = set()
        used: set[int] = set()
        for n in (4, 3, 2, 1):
            for i in range(len(words) - n + 1):
                span = range(i, i + n)
                if used & set(span):
                    continue
                raw = [w for w, _ in words[i : i + n]]
                phrase = re.sub(r"['’]s$", "", " ".join(raw)).rstrip(".,'’")
                key = phrase.lower()
                if not raw[0][0].isupper():
                    continue
                if key in self._regions or key in self._country_lookup or (key + ".") in self._country_lookup:
                    p = self.find(phrase) or self.find(phrase + ".")
                    if p:
                        p = replace(p, role=self._role(words, i, n, phrase, text))
                        found.setdefault(p.name, p)
                        used |= set(span)
                        cc = self._country_lookup.get(key) or self._country_lookup.get(key + ".")
                        if cc:
                            ccs.add(cc)
        for n in (3, 2, 1):
            for i in range(len(words) - n + 1):
                span = range(i, i + n)
                if used & set(span):
                    continue
                raw = [w for w, _ in words[i : i + n]]
                phrase = re.sub(r"['’]s$", "", " ".join(raw)).rstrip(".,'’")
                if len(phrase) < 4 or phrase in _STOP or not all(w[0].isupper() for w in raw):
                    continue
                # A single capitalised word next to another one is usually a person's name.
                if n == 1 and _name_like(words, i, text) and phrase.lower() not in ("kyiv", "kiev"):
                    continue
                p = next((q for cc in ccs if (q := self.find(phrase, cc))), None) or self.find(phrase, min_pop=250_000)
                p = p or self.province(phrase, ccs)
                if p and (p.kind == "city" or p.country):
                    p = replace(p, role=self._role(words, i, n, phrase, text))
                    found.setdefault(p.name, p)
                    used |= set(span)
        order = {"base": 0, "city": 1, "strait": 2, "region": 3, "sea": 4, "country": 5}
        return sorted(found.values(), key=lambda p: (order.get(p.kind, 9), p.radius_km))[:limit]


_PREP = {"in", "at", "near", "on", "off", "over", "around", "across", "inside", "outside", "into", "hits", "hit", "strikes", "against",
         "through", "from", "hitting", "targeting", "rock", "rocks", "leaves", "invades", "toward", "towards", "of", "battles", "batters"}  # fmt: skip
_ACTS = {"attack", "attacks", "strikes", "strike", "launches", "fires", "bombs", "shells", "kills", "says", "vows", "claims", "warns",
         "hits", "downs", "denies", "threatens", "attacked", "launched", "struck", "backs", "blames", "believed", "urges", "seizes",
         "deploys", "sends", "accuses", "captures", "successfully", "uses", "has", "condemns", "announces", "forces"}  # fmt: skip


def _is_demonym(phrase: str) -> bool:
    w = phrase.split()[-1].lower()
    return w in ("houthi", "houthis", "hezbollah", "taliban", "idf", "saudi", "kremlin") or (
        w.endswith(("an", "ese", "ish", "ian", "i", "ch", "ic", "ali")) and phrase in _COUNTRY_WORDS
    )


def _name_like(words: list, i: int, text: str) -> bool:
    """True when the word touches another capitalised word that isn't sentence-initial noise."""

    def cap(j: int) -> bool:
        return 0 <= j < len(words) and words[j][0][0].isupper() and words[j][0].isalpha() and len(words[j][0]) > 2

    prev_adjacent = i > 0 and text[words[i - 1][1] + len(words[i - 1][0]) : words[i][1]] == " "
    next_adjacent = i + 1 < len(words) and text[words[i][1] + len(words[i][0]) : words[i + 1][1]] == " "
    # Title-Case headlines capitalise everything, so adjacency says nothing there.
    caps = sum(w[0].isupper() for w, _ in words)
    if caps > 0.6 * len(words):
        return False
    return (prev_adjacent and cap(i - 1) and i - 1 > 0) or (next_adjacent and cap(i + 1))


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def _unit(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p = math.radians
    a = math.sin(p(lat2 - lat1) / 2) ** 2 + math.cos(p(lat1)) * math.cos(p(lat2)) * math.sin(p(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def _bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p = math.radians
    y = math.sin(p(lon2 - lon1)) * math.cos(p(lat2))
    x = math.cos(p(lat1)) * math.sin(p(lat2)) - math.sin(p(lat1)) * math.cos(p(lat2)) * math.cos(p(lon2 - lon1))
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def _compass(b: float) -> str:
    return ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[int((b + 22.5) // 45) % 8]


_instance: Gazetteer | None = None


def gazetteer() -> Gazetteer:
    global _instance
    with _lock:
        if _instance is None:
            _instance = Gazetteer()
        return _instance


@functools.lru_cache(maxsize=20_000)
def near(lat: float, lon: float) -> tuple[str, str]:
    return gazetteer().near(lat, lon)
