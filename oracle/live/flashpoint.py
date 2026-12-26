"""Flashpoint: is it about to happen, or is it only talk?

For one country Oracle puts two things side by side. **Talk** is what people say: prediction markets on
strikes and invasions, and headlines about plans and threats. **Movement** is what it takes to do it:
warships reported nearby, military aircraft broadcasting, GPS interference above that country's own
usual level, the internet going down. Then one plain verdict, and what it can't see.

Talk often runs ahead of anything real, and real strikes are often prepared in silence, so neither
column settles it alone. Countries and regions only: no targets, no positions of units.
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np

from ..gazetteer import _COUNTRY_WORDS, distance_km, gazetteer
from ..sweep import country_box

UTC = timezone.utc
TRACK = Path(__file__).resolve().parent.parent / "data" / "flash_track.json"
NEAR_KM = 1500  # a carrier's aircraft reach about this far
LIVELY = 0.05  # a price worth naming
JUMPED = 0.04

# --------------------------------------------------------------------------- which country is a question about?

FORCE = re.compile(
    r"\b(strikes?|invades?|invasion of|attacks?|bombs?|military (?:action|operation|strike|clash|offensive)|declares? war|ground offensive|blockades?|at war)\b", re.I
)
NOT_FORCE = re.compile(r"\bends\b|\bannounces? (?:the )?end\b|ceasefire|\d+ (?:or more )?countr|another country|\bcyber|terror|companies|hunger strike|labou?r|workers|\bnot\b|peace", re.I)


@lru_cache(maxsize=1)
def _names() -> tuple[re.Pattern, dict[str, str]]:
    g = gazetteer()
    cc = {v: k for k, v in g.countries.items()} | dict(_COUNTRY_WORDS)
    cc = {k: v for k, v in cc.items() if k not in ("Georgia", "Jersey", "Jordan") or k == "Jordan"}
    alt = "|".join(re.escape(k) for k in sorted(cc, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z])({alt})(?![A-Za-z])"), cc


def countries_in(text: str) -> list[tuple[int, str]]:
    """(position, country code) of every country named, by name or adjective."""
    rx, cc = _names()
    return [(m.start(), cc[m[1]]) for m in rx.finditer(text)]


def target(question: str) -> str | None:
    """Country code that force would be used on or against: "Will the U.S. invade Cuba" is about Cuba."""
    m = FORCE.search(question)
    if not m or NOT_FORCE.search(question):
        return None
    named = countries_in(question)
    if m[1].lower() != "at war" and (after := [c for i, c in named if i > m.start()]):
        return after[0]
    # "US x Cuba military clash", "the US and Iran at war": the second one named
    before = list(dict.fromkeys(c for i, c in named if i < m.start()))
    if len(before) >= 2:
        return before[1]
    return before[0] if before and " x " in question else None  # "NATO x Russia"


def _open(q: dict, t: float) -> bool:
    try:
        end = datetime.fromisoformat((q.get("ends") or "").replace("Z", "+00:00"))
    except ValueError:
        return False
    return end.timestamp() > t and (end.timestamp() - t) < 400 * 86400 and 0.002 < q["p"] < 0.995


def markets(h, t: float | None = None) -> dict[str, list[dict]]:
    """Open strike and invasion questions by the country they are about, most traded first."""
    t = t or time.time()
    out: dict[str, list[dict]] = {}
    for q in (h.db.get("odds") or {}).get("questions", []):
        if _open(q, t) and (cc := target(q["question"])):
            keep = ("id", "by", "question", "p", "day_move", "ends", "volume", "url")
            out.setdefault(cc, []).append({k: q[k] for k in keep})
    for qs in out.values():
        qs.sort(key=lambda q: (q["by"] != "Polymarket", -q["volume"]))
    return out


def lead(qs: list[dict]) -> dict:
    """The question that says most about now: the busiest one closing within six weeks, else the busiest."""
    soon = datetime.now(UTC) + timedelta(days=45)
    near = [q for q in qs if datetime.fromisoformat(q["ends"].replace("Z", "+00:00")) < soon]
    return (near or qs)[0]


def board(h, limit: int = 8) -> list[dict]:
    """Countries people are betting on right now. Instant: prices only."""
    g = gazetteer()
    rows = []
    for cc, qs in markets(h).items():
        q = lead(qs)
        move = max((x["day_move"] for x in qs), key=abs)
        if q["p"] < 0.03 and abs(move) < JUMPED:
            continue
        p = g.country_place(cc)
        rows.append({"cc": cc, "country": g.countries.get(cc, cc), "p": q["p"], "day_move": move, "question": q["question"], "url": q["url"],
                     "lat": p.lat if p else None, "lon": p.lon if p else None})  # fmt: skip
    return sorted(rows, key=lambda r: -(r["p"] + 3 * abs(r["day_move"])))[:limit]


# --------------------------------------------------------------------------- how good are such prices?


def track_record(p: float) -> dict | None:
    """What happened to past strike and invasion questions priced like this six days before their deadline."""
    try:
        d = json.loads(TRACK.read_text())
    except (OSError, ValueError):
        return None
    b = next((b for b in d["bins"] if b["from"] <= p < b["to"]), None)
    return {**b, "days_before": d["days_before"], "until": d["until"]} if b else None


# --------------------------------------------------------------------------- talk and movement in the live picture

MOVES = re.compile(
    r"\b(warships?|carriers?|destroyers?|frigates?|submarines?|troops|marines|special forces|reservists?|bombers?|fighter jets|air defen[cs]e|"
    r"deploy\w*|mobili[sz]\w*|build-?up|massing|amass\w*|evacuat\w*|embass(?:y|ies)|diplomats?|airspace|no-fly|leave (?:the country|immediately))\b", re.I
)
SAYS = re.compile(r"\b(plans?|planning|threat\w*|threaten\w*|warns?|warning|weighs?|consider\w*|options?|could|may|might|prepar\w*|vows?|ultimatum|possible|fears?|decid\w*)\b", re.I)
HITS = re.compile(r"\b(kills?|killed|wounded|injured|struck|shell(?:s|ed|ing)|airstrikes?|bombard\w*|explosions?|intercept\w*|downed)\b", re.I)


def _about(s, cc: str, name: str) -> bool:
    return s.country == name or any(c == cc for _, c in countries_in(s.title))


def stories(h, cc: str) -> dict[str, list[dict]]:
    """The live situations about a country, as fighting, reported moves, and talk."""
    name = gazetteer().countries.get(cc, cc)
    out: dict[str, list[dict]] = {"fighting": [], "moves": [], "talk": []}
    for s in sorted(h.situations, key=lambda s: -s.score):
        if s.layer not in ("conflict", "naval", "air", "maritime", "unrest") or not _about(s, cc, name):
            continue
        row = {"id": s.id, "title": s.title, "outlets": s.outlets, "last": s.last.isoformat(timespec="minutes"), "doubt": (s.doubt or {}).get("verdict", ""),
               "url": (s.reports or [{}])[0].get("url", ""), "lat": s.lat, "lon": s.lon}  # fmt: skip
        if s.layer == "conflict" and s.country == name and (s.toll or s.sensors or HITS.search(s.title)) and not (SAYS.search(s.title) and not s.toll):
            out["fighting"].append(row)
        elif s.layer in ("naval", "maritime") or MOVES.search(s.title):
            out["moves"].append(row)
        elif FORCE.search(s.title) or SAYS.search(s.title):
            out["talk"].append(row)
    return out


def ships_near(h, lat: float, lon: float) -> list[dict]:
    from . import fleet

    rows = h.ships or fleet.current(h.db.get("fleet_reports") or [])
    return [
        {k: s.get(k) for k in ("name", "hull", "kind", "where", "status", "as_of", "age_days")} | {"km": round(float(distance_km(lat, lon, s["lat"], s["lon"])))}
        for s in rows
        if s["status"] != "in port" and distance_km(lat, lon, s["lat"], s["lon"]) <= NEAR_KM and s["age_days"] <= 21
    ]


def aircraft(h, cc: str, box: tuple) -> dict:
    """Military aircraft broadcasting over and around the country now, against Oracle's own earlier looks."""
    from .movers import air_around

    w, s, e, n = box
    p = gazetteer().country_place(cc)
    pts = [(p.lat, p.lon)] if p else []
    if distance_km(s, w, n, e) > 900:
        pts += [(s + (n - s) / 2, w + (e - w) * f) for f in (0.2, 0.8)]
    seen: dict[str, dict] = {}
    for la, lo in pts:
        for a in air_around(la, lo, 250):
            seen[a["id"]] = a
    mil = [a for a in seen.values() if a.get("mil")]
    key, t = f"flash_air:{cc}", time.time()
    past = [x for x in h.db.get(key) or [] if t - x[0] < 45 * 86400]
    base = [x[1] for x in past if t - x[0] > 6 * 3600]
    if seen:
        h.db.put(key, [*past, [round(t), len(mil), len(seen)]][-400:])
    roles: dict[str, int] = {}
    for a in mil:
        roles[a.get("role") or "other"] = roles.get(a.get("role") or "other", 0) + 1
    usual = float(np.median(base)) if len(base) >= 6 else None
    return {"military": len(mil), "all": len(seen), "roles": roles, "usual": usual, "raised": usual is not None and len(mil) >= max(6, 2.5 * usual)}


def _jam_share(day: str, box: tuple, c: httpx.Client) -> tuple[str, float, int] | None:
    import h3

    try:
        r = c.get(f"https://gpsjam.org/data/{day}-h3_4.csv")
    except httpx.HTTPError:
        return None
    if r.status_code != 200 or not r.text.startswith("hex"):
        return None
    w, s, e, n = box
    bad = tot = 0
    for row in csv.reader(io.StringIO(r.text)):
        if row[0] == "hex":
            continue
        la, lo = h3.cell_to_latlng(row[0])
        if s <= la <= n and w <= lo <= e:
            bad += max(int(row[2]) - 1, 0)
            tot += int(row[1]) + int(row[2])
    return day, bad / tot if tot else 0.0, tot


def jamming(box: tuple) -> dict | None:
    """Share of aircraft losing GPS over the country on the newest day, against the week before."""
    today = datetime.now(UTC).date()
    with httpx.Client(timeout=25) as c, ThreadPoolExecutor(4) as ex:
        got = sorted(x for x in ex.map(lambda k: _jam_share((today - timedelta(days=k)).isoformat(), box, c), range(1, 9)) if x)
    if not got or got[-1][2] < 30:
        return None
    now, before = got[-1], [x[1] for x in got[:-1] if x[2] >= 30]
    usual = float(np.median(before)) if before else None
    return {"day": now[0], "share": round(now[1], 3), "usual": None if usual is None else round(usual, 3), "raised": now[1] >= 0.03 and now[1] >= 2 * (usual or 0.0)}


def internet(cc: str) -> dict | None:
    from .history import outages

    end = datetime.now(UTC).date()
    try:
        d = outages(cc, end - timedelta(days=9), end)
    except (httpx.HTTPError, ValueError, KeyError):
        return None
    late = {k: v for k, v in d.items() if date.fromisoformat(k) >= end - timedelta(days=2)}
    return {"hours": round(sum(late.values()), 1), "raised": sum(late.values()) >= 6}


# --------------------------------------------------------------------------- the verdict


def verdict(talk: bool, reported: int, sensed: list[str], fighting: int) -> tuple[str, str]:
    """(short label, one plain sentence)."""
    if fighting >= 2:
        return "already happening", "Force is already being used there; the question is how far it goes."
    if sensed and talk:
        return "talk and movement", f"People expect it, and something has moved: {'; '.join(sensed)}."
    if sensed:
        return "movement, little talk", f"Hardly anyone is betting on it, but something has moved: {'; '.join(sensed)}."
    if reported and talk:
        n = "One story reports" if reported == 1 else f"{reported} stories report"
        return "talk, and reported moves", f"{n} forces moving or people leaving. None of Oracle's own sensors shows it."
    if talk:
        return "only talk", "Prices and headlines are up, but Oracle sees and hears of no forces moving."
    return "quiet", "No unusual talk and no movement that Oracle can see."


def assess(h, where: str) -> dict:
    """Everything above for one country. Slow parts run side by side: about 10-20 s."""
    g = gazetteer()
    p = g.find(where) or g.locate(where)
    name = p.country or p.name if p else where
    cc = next((k for k, v in g.countries.items() if v == name), None)
    if cc is None:
        raise KeyError(f"{where} isn't a country Oracle knows")
    home = g.country_place(cc)
    box = country_box(cc, 1.0)
    if home is None or box is None:
        raise KeyError(f"no map data for {name}")
    if not h.db.get("odds"):
        from . import odds

        odds.update(h)
    from ..passes import next_looks

    with ThreadPoolExecutor(4) as ex:
        fs = {"air": ex.submit(aircraft, h, cc, box), "jam": ex.submit(jamming, box), "net": ex.submit(internet, cc), "looks": ex.submit(next_looks, home.lat, home.lon, 7)}
        got: dict = {}
        for k, f in fs.items():
            try:
                got[k] = f.result()
            except Exception:  # noqa: BLE001 - one blind sense is listed below, not fatal
                got[k] = None
    qs = markets(h).get(cc, [])
    st = stories(h, cc)
    ships = ships_near(h, home.lat, home.lon)
    q = lead(qs) if qs else None
    jump = max((x["day_move"] for x in qs), key=abs, default=0.0)
    talk = bool(q and (q["p"] >= LIVELY or jump >= JUMPED)) or len(st["talk"]) >= 2
    air, jam, net = got["air"], got["jam"], got["net"]
    sensed = []
    if ships:
        n = len(ships)
        sensed.append(f"{n} US carrier{'s' * (n > 1)} or big amphibious ship{'s' * (n > 1)} reported within {NEAR_KM:,} km")
    if air and air["raised"]:
        sensed.append(f"{air['military']} military aircraft on the air against about {air['usual']:.0f} usually")
    if jam and jam["raised"]:
        sensed.append(f"GPS trouble for {jam['share']:.0%} of aircraft on {jam['day']}, against {jam['usual'] or 0:.0%}")
    if net and net["raised"]:
        sensed.append(f"internet outages adding up to {net['hours']:.0f} hours in three days")
    label, line = verdict(talk, len(st["moves"]), sensed, len(st["fighting"]))
    blind = ["Forces that keep their radios and transponders off", "Orders, and anything decided in private"]
    if not air or air["all"] < 25:
        blind.insert(0, f"The air: only {air['all'] if air else 0} aircraft are heard there now, so an empty sky means little")
    blind.append("Smaller warships: the public fleet tracker lists only carriers and big amphibious ships")
    blind += [f"{n} (no answer)" for k, n in (("jam", "GPS interference"), ("net", "Internet outages"), ("looks", "Satellite pass times")) if got[k] is None]
    return {
        "country": name, "cc": cc, "lat": home.lat, "lon": home.lon, "verdict": label, "line": line,
        "talk": {"raised": talk, "lead": q, "jump": jump, "markets": qs[:6], "record": track_record(q["p"]) if q else None, "stories": st["talk"][:5]},
        "movement": {"sensed": sensed, "reported": st["moves"][:6], "ships": ships, "aircraft": air, "jamming": jam, "internet": net},
        "fighting": st["fighting"][:6],
        "looks": {k: v for k, v in (got["looks"] or {}).items() if v},
        "blind": blind, "at": datetime.now(UTC).isoformat(timespec="minutes"),
    }  # fmt: skip


__all__ = ["assess", "board", "countries_in", "markets", "target", "track_record", "verdict"]
