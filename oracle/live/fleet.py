"""Where are the US Navy's carriers and big amphibs? Reported positions, honestly aged.

USNI News publishes a weekly Fleet and Marine Tracker from Navy and public data, giving
each deployed ship's *region* ("in the Arabian Sea"). Oracle reads it, keeps which ship was
last reported where and when, and grows the uncertainty with age: a carrier covers
~700 nautical miles a day, so a week-old region says little about where it is now.

It never pretends to a live position. Finding the ship is imagery's job (``oracle.berths``
for harbours; coastal passes for straits), and what imagery shows is reported separately.
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timedelta, timezone

from ..gazetteer import REGIONS, gazetteer
from .feeds import _get, _tag, _when
from .model import Signal, now, sid

FEEDS = ("https://news.usni.org/feed", "https://news.usni.org/category/fleet-tracker/feed")
SHIPS = {
    "CVN-68": "USS Nimitz", "CVN-69": "USS Dwight D. Eisenhower", "CVN-70": "USS Carl Vinson", "CVN-71": "USS Theodore Roosevelt",
    "CVN-72": "USS Abraham Lincoln", "CVN-73": "USS George Washington", "CVN-74": "USS John C. Stennis", "CVN-75": "USS Harry S. Truman",
    "CVN-76": "USS Ronald Reagan", "CVN-77": "USS George H.W. Bush", "CVN-78": "USS Gerald R. Ford", "CVN-79": "USS John F. Kennedy",
    "LHD-1": "USS Wasp", "LHD-2": "USS Essex", "LHD-3": "USS Kearsarge", "LHD-4": "USS Boxer", "LHD-5": "USS Bataan",
    "LHD-7": "USS Iwo Jima", "LHD-8": "USS Makin Island", "LHA-6": "USS America", "LHA-7": "USS Tripoli", "LHA-8": "USS Bougainville",
}  # fmt: skip
HOMEPORT = {
    "CVN-68": "Naval Station Norfolk", "CVN-69": "Naval Station Norfolk", "CVN-70": "Naval Air Station North Island",
    "CVN-71": "Naval Air Station North Island", "CVN-72": "Naval Air Station North Island", "CVN-73": "Yokosuka",
    "CVN-74": "Newport News Shipbuilding", "CVN-75": "Naval Station Norfolk", "CVN-76": "Naval Base Kitsap-Bremerton",
    "CVN-77": "Naval Station Norfolk", "CVN-78": "Naval Station Norfolk", "CVN-79": "Newport News Shipbuilding",
}  # fmt: skip
_HULL = re.compile(r"\b(CVN|LHD|LHA)[\s\-–]*(\d{1,2})\b")
_SENTENCE = re.compile(r"(?<![A-Z])(?<!\bCalif)(?<!\bVa)(?<!\bFla)(?<!\bWash)(?<!\bMiss)\.\s+(?=[A-Z])")
_PORTS = {
    "north island": "Naval Air Station North Island", "san diego": "Naval Air Station North Island", "norfolk": "Naval Station Norfolk",
    "bremerton": "Naval Base Kitsap-Bremerton", "yokosuka": "Yokosuka", "sasebo": "Sasebo", "pearl harbor": "Pearl Harbor",
    "newport news": "Newport News Shipbuilding", "mayport": "Naval Station Mayport",
}  # fmt: skip


def _plain(content: str) -> str:
    c = re.sub(r"<h2[^>]*>(.*?)</h2>", lambda m: "\n@@" + re.sub(r"<[^>]+>", "", m.group(1)) + "\n", content, flags=re.S)
    c = re.sub(
        r"<(?:figcaption|p class=\"wp-caption)[^>]*>.*?</(?:figcaption|p)>", " ", c, flags=re.S
    )  # photo captions are old news
    c = re.sub(r"</(?:p|li|h3|h4|div|tr)>", "\n", c)
    return re.sub(r"[ \t]+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c)))


def parse_tracker(content: str, when: datetime, url: str = "") -> dict[str, dict]:
    """hull -> {name, status, where, lat, lon, radius_km, as_of, text}."""
    from ..berths import HARBORS

    out: dict[str, dict] = {}
    g = gazetteer()
    for sec in _plain(content).split("\n@@")[1:]:
        head, _, body = sec.partition("\n")
        head = head.strip()
        region = re.sub(r"^(?:In|Off|Near|At)\s+(?:the\s+)?", "", head).strip(" .")
        for line in body.split("\n"):
            if (
                "US Navy photo" in line
                or "Marine Corps photo" in line
                or "homeported" in line
                and "operating" not in line
                and len(line) > 400
            ):
                continue
            for m in _HULL.finditer(line):
                hull = f"{m.group(1)}-{int(m.group(2))}"
                if hull not in SHIPS:
                    continue
                s = line.lower()
                # The sentence that mentions the hull, not the whole paragraph.
                cuts = [0] + [x.end() for x in _SENTENCE.finditer(line)] + [len(line)]
                sent = next(line[a:b] for a, b in zip(cuts, cuts[1:], strict=False) if a <= m.start() < b).strip(" .")
                low = sent.lower()
                # "departed Wednesday and returned Thursday to Norfolk": the last verb is where it is.
                moves = list(
                    re.finditer(
                        r"\b(in port|returned|pierside|arrived|arrives|port visit|moored|departed|operating|underway|transited)\b",
                        low,
                    )
                )
                last = moves[-1] if moves else None
                in_port = bool(last) and last.group(1) not in ("departed", "operating", "underway", "transited")
                tail = low[last.start() :] if last else low
                port = next((v for k, v in _PORTS.items() if k in tail), None) if in_port else None
                if port and port in HARBORS:
                    h = HARBORS[port]
                    lat, lon, where, r, status = h.lat, h.lon, port, 3.0, "in port"
                else:
                    p = g.find(region) or g.locate(region) or g.locate(sent)
                    if p is None:
                        continue
                    lat, lon, where, r = p.lat, p.lon, p.name, p.radius_km
                    ashore = p.kind not in ("sea", "strait")  # a section headed "In Map Ta Phut, Thailand"
                    status = "in port" if ashore else "at sea"
                    if in_port and (q := g.locate(sent)) and q.kind in ("base", "city"):
                        lat, lon, where, r, status = q.lat, q.lon, q.label, 15.0, "in port"
                rec = {"hull": hull, "name": SHIPS[hull], "status": status, "where": where, "lat": lat, "lon": lon, "radius_km": r,
                       "as_of": when.date().isoformat(), "text": re.sub(r"\s+", " ", sent)[:300], "url": url, "section": head}  # fmt: skip
                informative = (
                    bool(re.search(r"\b(?:is|are|was|returned|arrived|departed|operating|transit\w*|remains?)\b", low))
                    and "homeported" not in low
                )
                rec["_w"] = 2 * informative + (status == "in port") + ("carrier" in s)
                if hull not in out or rec["_w"] > out[hull]["_w"]:
                    out[hull] = rec
    for v in out.values():
        v.pop("_w")
    return out


def reports(limit: int = 14) -> list[dict]:
    """Recent tracker articles, newest first: {date, url, ships}."""
    seen: dict[str, dict] = {}
    err = None
    for f in FEEDS:
        try:
            xml = _get(f).text
        except Exception as exc:  # noqa: BLE001
            err = exc
            continue
        for m in re.finditer(r"<item>(.*?)</item>", xml, re.S):
            it = m.group(1)
            title = _tag(it, "title")
            if "Marine Tracker" not in title:
                continue
            url = _tag(it, "link")
            c = re.search(r"<content:encoded><!\[CDATA\[(.*?)\]\]>", it, re.S)
            t = _when(_tag(it, "pubDate"))
            if url in seen or not c or not t:
                continue
            seen[url] = {"date": t.date().isoformat(), "url": url, "title": title, "ships": parse_tracker(c.group(1), t, url)}
    if not seen and err:
        raise err
    return sorted(seen.values(), key=lambda r: r["date"], reverse=True)[:limit]


def current(reps: list[dict]) -> list[dict]:
    """Last word on each ship, with how far it could have gone since."""
    out: dict[str, dict] = {}
    for r in reps:
        for hull, s in r["ships"].items():
            if hull not in out:
                out[hull] = dict(s)
    for s in out.values():
        age = (now().date() - datetime.fromisoformat(s["as_of"]).date()).days
        s["age_days"] = age
        # 30 kt is possible, ~15 kt sustained is typical. In port, it may simply still be there.
        s["reach_km"] = round(s["radius_km"] + (0 if s["status"] == "in port" else 650) * min(age, 21))
        s["homeport"] = HOMEPORT.get(s["hull"])
        s["kind"] = "aircraft carrier" if s["hull"].startswith("CVN") else "amphibious assault ship"
    return sorted(out.values(), key=lambda s: (not s["hull"].startswith("CVN"), s["age_days"], s["hull"]))


def signals(ships: list[dict]) -> list[Signal]:
    out = []
    for s in ships:
        if s["age_days"] > 21 or s["status"] != "at sea" and s["where"] in REGIONS and REGIONS[s["where"]][2] == "sea":
            continue
        verb = (
            "reported in port at"
            if s["status"] == "in port"
            else "reported in the"
            if REGIONS.get(s["where"], (0, 0, ""))[2] in ("sea", "strait")
            else "reported at"
        )
        t = datetime.fromisoformat(s["as_of"]).replace(tzinfo=timezone.utc) + timedelta(hours=12)
        out.append(
            Signal(sid("fleet", s["hull"], s["as_of"]), "fleet", "naval", min(t, now()), s["lat"], s["lon"],
                   f"{s['name']} ({s['hull']}) {verb} {s['where']}", 0.45 if s["hull"].startswith("CVN") else 0.3, 0.9,
                   s["radius_km"], s["url"], s["where"], "", {k: s[k] for k in ("hull", "name", "status", "age_days", "kind")})
        )  # fmt: skip
    return out
