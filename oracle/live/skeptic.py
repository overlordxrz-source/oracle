"""The Skeptic: tries to break every conclusion Oracle reaches.

The rest of Oracle collects reasons to believe. This asks the opposite, with no language model needed:

  place     do the headlines name another country than the pin?
  echo      are ten outlets really one text, copied?
  stale     is this an anniversary, a trial, an old attack told again?
  talk      is it a threat, a plan or a denial, rather than something that happened?
  drill     an exercise, a film, a figure of speech?
  numbers   do the reports contradict each other on the dead?
  silent    would a working sense have noticed this, and did it say nothing?
  innocent  was there an earthquake or a rocket launch at that place and hour?

Each objection has a force. Together they give "stands", "shaky" or "falls", and lower the confidence.
It also names the one observation that would settle the claim, and sends shaky claims to the front
of the satellites' queue. How well this works is measured on real stories with planted errors.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass

SHAKY, FALLS = 0.45, 0.8

_YEAR = re.compile(r"\b(19[4-9]\d|20[0-4]\d)\b")
_STALE = re.compile(
    r"\banniversar|\byears? (?:on|after|ago|later|since)\b|\bdecades? (?:on|after|ago|later|since)\b|\bcommemorat|\bmemorial\b|\bremember(?:s|ed|ing|ance)?\b"
    r"|\bsentenc(?:ed|ing)\b|\bon trial\b|\btrial\b|\bconvicted\b|\bpleads?\b|\bverdict\b|\bappeals? court\b|\binquiry\b|\binquest\b|\bdocumentary\b|\bmuseum\b|\bsurvivors? recall|\bveteran|\bhistory of\b|\blooks? back\b",
    re.I,
)
_TALK = re.compile(
    r"\b(?:threatens?|warns?|vows?|could|would|might|may|plans? to|prepares? to|ready to|considers?|considering|urges?|calls? (?:on|for)|demands?|fears? of|risk of|if)\b"
    r"|\bden(?:y|ies|ied)\b|\bruled? out\b|\bfalse claims?\b|\bunfounded\b|\bdebunk|\bhoax\b|\brumou?rs?\b|\bfake\b",
    re.I,
)
_DONE = re.compile(
    r"\b(?:kill(?:s|ed)?|dead|dies|died|wounded|injur(?:es|ed)|hit|hits|struck|strikes|destroy(?:s|ed)|explod(?:es|ed)|explosions?|seiz(?:es|ed)|sank|sunk|collaps(?:es|ed)|attacked|shell(?:s|ed)|bomb(?:s|ed)|missing|evacuated|shot down|crash(?:es|ed))\b",
    re.I,
)
_DRILL = re.compile(
    r"\bdrills?\b|\bexercises?\b|\bsimulat(?:ed|es|ion)\b|\bmock\b|\brehears|\btraining\b|\bmovie\b|\bfilm\b|\btrailer\b|\bbox office\b|\bvideo game\b|\bseason \d|\bepisode\b"
    r"|\b(?:prices?|sales|demand|shares?|stocks?|growth|popularity) (?:explod|crash|collaps|surg)|\bexplosion (?:in|of) (?:prices?|sales|demand|popularity|growth|interest)\b",
    re.I,
)
_NUM = re.compile(
    r"\b(\d{1,3}(?:,\d{3})+|\d+|one|two|three|four|five|six|seven|eight|nine|ten|dozens?)\s+(?:\w+\s+){0,3}?(?:killed|dead|die[ds]?|deaths?|bodies|fatalities)\b"
    r"|\b(?:kill(?:s|ed|ing)?|toll (?:rises|climbs|jumps|reaches|hits|at|passes)(?: to)?|claims?)\s+(?:at least |over |more than |around |nearly |about |up to )?(\d{1,3}(?:,\d{3})+|\d+|one|two|three|four|five|six|seven|eight|nine|ten|dozens?)\b(?! (?:years?|days?|hours?|km|miles?|percent|times))",
    re.I,
)
_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())} | {"dozen": 12, "dozens": 24}
_BLAST = re.compile(r"\bexplo(?:sion|des|ded)|\bblast|\bair ?strike|\bmissile|\bbomb|\bdepot\b", re.I)


@dataclass
class Objection:
    kind: str
    text: str
    force: float  # 0 to 1

    def dict(self) -> dict:
        return asdict(self)


def _titles(s) -> list[str]:
    return [r["title"] for r in s.reports if r.get("title")] or [s.title]


def _same(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def _share(p: re.Pattern, ts: list[str]) -> float:
    return sum(bool(p.search(t)) for t in ts) / len(ts)


def place(s) -> Objection | None:
    from ..gazetteer import gazetteer
    from . import fusion

    known = set(gazetteer().countries.values())
    if s.country not in known or not s.reports:
        return None  # pinned to a sea, a strait or a loose region: no country to be wrong about
    said = Counter()
    ts = _titles(s)
    for t in ts:
        ps = fusion._places(t)
        if any(s.country in (p.country, p.name) for p in ps) or any(w.lower() in t.lower() for w in re.split(r", | of ", s.place) if len(w) > 3):
            said[s.country] += 1  # the pin's own place is named, whoever else is ("Houthi strike on Jizan")
            continue
        at = {p.country for p in ps if p.role == "at" and p.country in known} or {p.country for p in ps if p.country in known}
        for c in at:
            said[c] += 1
    if not said:
        return None
    top, n = said.most_common(1)[0]
    here = said[s.country]
    if top == s.country or top in s.place or s.country in top or here >= n:
        return None
    away = n / len(ts)
    f = min(0.85, 0.35 + 0.5 * away * (1 - here / n)) if n >= 2 or not here else 0.3
    return Objection("place", f"{n} of {len(ts)} headlines name {top}, but the pin is in {s.country}.", round(f, 2))


def echo(s) -> Objection | None:
    from .fusion import tokens

    ts = [set(tokens(t)) for t in _titles(s)]
    if len(ts) < 3:
        return None
    groups: list[set] = []
    for t in ts:
        if not any(_same(t, g) >= 0.75 for g in groups):
            groups.append(t)
    if len(groups) > max(1, len(ts) // 4):
        return None
    k = "one text" if len(groups) == 1 else f"{len(groups)} texts"
    return Objection("echo", f"{len(ts)} reports are really {k}, repeated. That's not {len(ts)} witnesses.", round(0.5 - 0.05 * (len(groups) - 1), 2))


def stale(s) -> Objection | None:
    ts = _titles(s)
    year = s.last.year

    def old(t: str) -> bool:
        ys = [int(y) for y in _YEAR.findall(t)]
        return bool(_STALE.search(t)) or any(y < year for y in ys)

    share = sum(old(t) for t in ts) / len(ts)
    if share < 0.4:
        return None
    return Objection("stale", "The headlines read like an old event told again: an anniversary, a trial or a past year.", round(0.35 + 0.5 * share, 2))


def talk(s) -> Objection | None:
    if s.layer not in ("conflict", "unrest", "maritime", "naval"):
        return None
    ts = _titles(s)
    just = sum(bool(_TALK.search(t)) and not _DONE.search(t) for t in ts) / len(ts)
    return Objection("talk", "Mostly words about what might happen, or denials. No report of something that did.", round(0.3 + 0.35 * just, 2)) if just >= 0.6 else None


def drill(s) -> Objection | None:
    share = _share(_DRILL, _titles(s))
    return Objection("drill", "It may be an exercise, a film or a figure of speech.", round(0.35 + 0.45 * share, 2)) if share >= 0.5 else None


def deaths(t: str) -> list[int]:
    out = []
    for a, b in _NUM.findall(t):
        w = (a or b).lower().replace(",", "")
        n = _WORDS.get(w, int(w) if w.isdigit() else None)
        if n and not (1900 <= n <= 2100):
            out.append(n)
    return out


def numbers(s) -> Objection | None:
    per = [max(d) for t in _titles(s) if (d := deaths(t))]
    if len(per) < 2:
        return None
    lo, hi = min(per), max(per)
    if hi < 3 * lo or hi - lo < 10:
        return None
    return Objection("numbers", f"The reports disagree on the dead: from {lo} to {hi}. Tolls grow, but this may also be two events mixed up.", round(min(0.4, 0.2 + 0.1 * math.log2(hi / lo)), 2))


def silent(s, hub=None) -> Objection | None:
    """A sense that should have noticed. Only used when that sense is known to be working."""
    if hub is None:
        return None
    up = {f.name for f in hub.feeds if f.status()["state"] == "ok"}
    kinds = {x.get("kind") for x in s.sensors}
    if s.layer == "quake" and s.reports and not kinds & {"quake"} and "usgs" in up and not any(m.startswith("usgs") for m in s.members):
        return Objection("silent", "The world's seismometers have no earthquake there.", 0.6)
    if s.layer == "fire" and s.reports and "heat" not in kinds and "firms" in up and s.radius_km <= 40:
        return Objection("silent", "Satellites that see heat found no fire there in the last day. Cloud can hide one.", 0.35)
    return None


def innocent(s, hub=None) -> Objection | None:
    """Something harmless with the same footprint, at the same place and hour."""
    if hub is None or s.layer != "conflict" or not any(_BLAST.search(t) for t in _titles(s)):
        return None
    from ..gazetteer import distance_km

    with hub.lock:
        near = [x for x in hub.signals.values() if x.layer in ("quake", "launch") and abs((x.time - s.first).total_seconds()) < 6 * 3600]
    for x in near:
        d = distance_km(s.lat, s.lon, x.lat, x.lon)
        if d < 80 + s.radius_km:
            what = "An earthquake" if x.layer == "quake" else "A rocket launch"
            return Objection("innocent", f"{what} happened {d:.0f} km away within hours. People may have felt or seen that.", 0.4)
    return None


ATTACKS = (place, echo, stale, talk, drill, numbers)


def _disproof(s, obs: list[Objection]) -> str:
    kinds = {o.kind for o in obs}
    if "place" in kinds:
        return "The town's name in local-language reports."
    if "stale" in kinds:
        return "The earliest copy of this story, with its date."
    if "echo" in kinds:
        return "A report by someone who was there, not citing the others."
    if s.layer == "conflict" and any(_BLAST.search(t) for t in _titles(s)):
        return "The ground itself. A large blast shakes nearby earthquake sensors, and burnt ground shows on the next clear satellite pass."
    if s.layer in ("fire", "flood", "disaster", "volcano"):
        return "The next clear satellite pass. No scar, flood or slide there means the report is wrong or misplaced."
    if s.layer in ("maritime", "naval"):
        return "Radar from orbit on the reported position, and the ship's own signal."
    return "A second, independent source with a dated picture."


def attack(s, hub=None) -> dict:
    """Every objection to one situation, strongest first, and what is left standing."""
    obs = [o for f in ATTACKS if (o := f(s))]
    obs += [o for f in (silent, innocent) if (o := f(s, hub))]
    im = (s.imagery or {}).get("status")
    if im == "nothing":
        obs.append(Objection("unseen", "Oracle's own satellite check found no trace of it.", 0.5))
    doubt = 1 - math.prod(1 - o.force for o in obs)
    if im == "confirmed":
        doubt *= 0.4  # seen from orbit: objections to the reporting weigh less
    if len({x.get("kind") for x in s.sensors} & {"heat", "quake", "outage", "blast"}) >= 1:
        doubt *= 0.8
    verdict = "falls" if doubt >= FALLS else "shaky" if doubt >= SHAKY else "stands"
    return {
        "verdict": verdict,
        "doubt": round(doubt, 2),
        "confidence_after": round(s.confidence * (1 - 0.7 * doubt), 2),
        "objections": [o.dict() for o in sorted(obs, key=lambda o: -o.force)],
        "disproof": _disproof(s, obs),
    }
