"""Reading headlines: is this about conflict, shipping, unrest or a fleet, and how bad?

Rules, not a model: they run on thousands of headlines a minute on any laptop, and when one
is wrong you can see why. Tuned on real front pages. The hard part is what to ignore: courts,
sport, films and history are full of "attack", "strike", "battle" and "shot".
"""

from __future__ import annotations

import html
import re

# (pattern, severity). The strongest match sets the layer; severity says how big if true.
_RULES: list[tuple[str, str, float]] = [
    ("conflict", r"\bnuclear (?:strike|attack|test|explosion|weapon used)", 1.0),
    ("conflict", r"\b(?:ballistic|cruise|hypersonic) missiles?\b.{0,40}\b(?:hit|hits|fired|launched?|strikes?|struck|attack\w*|barrage|land\w*|over|at|toward)\b", 0.8),
    ("conflict", r"\b(?:fires?|fired|launch\w*|test-fires?)\b.{0,30}\b(?:ballistic|cruise|hypersonic)? ?missiles?\b", 0.75),
    ("conflict", r"\b(?:air ?strikes?|missile strikes?|missile attacks?|drone strikes?|drone attacks?|rocket attacks?|bombardment|barrage)\b", 0.75),
    ("conflict", r"\b(?:invasion|invades?|ground offensive|offensive|incursion)\b", 0.75),
    ("conflict", r"\b(?:shelling|shelled|artillery|bombed|bombing|bombs|bomb blast|car bomb|suicide bomb\w*|explosive drones?)\b", 0.65),
    ("conflict", r"\bstrikes? (?:kill|killed|kills|hit|hits|on|in|near|against|target\w*|across|leave)\b", 0.7),
    ("conflict", r"\battacks? (?:kill|killed|kills|on|in|near|against|leaves?|injures?|wounds?|triggers?)\b", 0.6),
    ("conflict", r"\b(?:clashes|gun ?battle|firefight|ambush\w*|insurgents?|militants?|rebels?|paramilitar\w+|jihadists?)\b", 0.5),
    ("conflict", r"\b(?:troops|soldiers|forces) (?:kill\w*|advance|capture\w*|seize\w*|storm\w*|enter\w*|fire\w*|clash\w*|shell\w*)\b", 0.6),
    ("conflict", r"\b(?:shot down|shoots? down|downed|intercept(?:s|ed)?)\b.{0,40}\b(?:drones?|missiles?|jets?|aircraft|helicopter)\b", 0.6),
    ("conflict", r"\b(?:mass graves?|massacre|war crimes?|ceasefire (?:violat\w+|collapse\w*|broken))\b", 0.5),
    ("conflict", r"\b(?:explosions?|blasts?)\b.{0,30}\b(?:heard|rock\w*|report\w*|kill\w*|injur\w*|plant|depot|base|airport|refinery|port)\b", 0.55),
    ("maritime", r"\b(?:tankers?|vessels?|ships?|cargo ship|freighter|ferry|bulker|carrier)\b.{0,45}\b(?:attack\w*|struck|hit|seiz\w+|hijack\w*|ablaze|fire|explosion|sunk|sinks?|sinking|missile|mine|boarded|detained|aground|collision|collide\w*|disable\w*|capsiz\w+)\b", 0.7),
    ("maritime", r"\b(?:attack\w*|seiz\w+|hijack\w*|sinks?|sank|torpedo\w*|disable\w*|boards?|fired? (?:on|at))\b.{0,45}\b(?:tankers?|vessels?|ships?|boats?|freighter|bulker)\b", 0.7),
    ("maritime", r"\b(?:piracy|pirates?|blockade|undersea cables?|submarine cables?|subsea cables?|cable (?:cut|damage\w*|sever\w*))\b", 0.65),
    ("naval", r"\b(?:carrier strike group|aircraft carrier|amphibious ready group|warships?|destroyers?|frigates?|submarines?|naval (?:drill|exercise|force)s?|(?:navy|naval|pacific|black sea|baltic|northern|5th|6th|7th) fleet)\b", 0.4),
    ("unrest", r"\b(?:coup|martial law|state of emergency|mutiny)\b", 0.8),
    ("unrest", r"\b(?:riots?|rioters?|violent protests?|tear gas|protesters? (?:kill\w*|clash\w*|storm\w*)|(?:deadly|violent|brutal) crackdown)\b", 0.5),
    ("unrest", r"\b(?:mass protests?|protests? (?:erupt|spread|grow)\w*|protesters|anti-government)\b", 0.35),
    ("disaster", r"\b(?:plane|jet|helicopter|airliner|train)\b.{0,25}\b(?:crash\w*|derail\w*)\b", 0.6),
    ("disaster", r"\b(?:earthquake|tsunami|landslide|mudslide|eruption|dam (?:burst|collapse)|flash floods?|floods? kill|typhoon|hurricane|cyclone)\b", 0.5),
]  # fmt: skip
RULES = [(layer, re.compile(rx, re.I), sev) for layer, rx, sev in _RULES]

# If any of these appear, "attack", "strike" and "battle" probably mean something else.
_NOISE = re.compile(
    r"\b(?:court|trial|jury|verdict|sentenc\w+|convict\w*|lawsuit|sues?|judge|prosecutor\w*|arraign\w*|murder (?:charge|case|suspect)|"
    r"heart attack|panic attack|shark attack|dog attack|cyber ?attack|verbal|labou?r strike|strike action|strike (?:pay|ballot|vote|deal)|"
    r"(?:rail|doctors?|nurses?|teachers?|bus|port workers?|pilots?|staff|workers?|junior) strikes?|union|unions|striker|strikers|"
    r"football|soccer|nfl|nba|mlb|nhl|cricket|rugby|tennis|golf|goal|league|premier|coach|playoffs?|quarterback|touchdown|ufc|boxing|"
    r"box office|film|movie|series finale|trailer|album|celebrity|actor|actress|netflix|video game|gaming|xbox|playstation|novel|"
    r"anniversary|years? ago|history of|historical|world war (?:i|ii|one|two)|wwii|civil war era|remember(?:s|ing)|memorial|museum|"
    r"obituary|dies aged|dies at|died aged|funeral|recipe|horoscope|stocks?|shares|nasdaq|earnings|prices? strike|strikes? (?:a )?deal|"
    r"lightning|gold strike|oil strike|opinion|editorial|column|analysis:|review:|podcast|quiz|crossword|parole|burglar\w*|robber\w*|"
    r"invasion day|home invasions?|bodies of|no (?:immediate )?plans?|bail|curfew|charges laid|not guilty|tobacco|retail|shoplifting|organi[sz]ed crime|in brief|what to know|as it happened|week in review|roundup|files reveal|declassified|in (?:19\d\d|20[01]\d)|behind schedule|cruise line|simulators?|stabbing|stabbed|domestic violence|shoplift\w*|school shooting|gunman|bar fight|road rage|carjack\w*|manslaughter|dui|"
    r"porch pirates?|reality (?:star|tv)|grinch|billboards?|visa reports?|courthouse|cases involving|gao report|christmas bills|bar (?:brawl|riot)|"
    r"explained)\b",
    re.I,
)
_ACQUISITION = re.compile(
    r"\b(?:contract|award\w*|unveil\w*|mou|signs?|delivers?|delivery|commission\w*|christen\w*|keel|prototype|concept|first glimpse|"
    r"gets? (?:new|another)|bid (?:for|to)|showcases?|displays?|what we know|ship ?yard|integration training|ship ?building|procure\w*|upgrade\w*|acquisition|receives?|trials?|budget|expo|manufactur\w+)\b",
    re.I,
)
_ACCIDENT = re.compile(
    r"\b(?:coal ?mines?|miners?|mine workers|factory|fireworks|gas leak|toxic gas\w*|warehouse|boiler|gas cylinder)\b", re.I
)
_HEDGE = re.compile(
    r"\b(?:vows?|threaten\w*|warns?|could|may|might|plans? to|considers?|weighs|fears?|if|would|talks|urges?|calls for|"
    r"ahead of|deal|truce|ceasefire|peace|why|what|how|explained?|questions?|should|debate|mulls?|says|adds?|tells?|touts?|hails?|praises?|condemns?|slams?|blames?|proposes?|"
    r"implications?|potential|possible|eyes|calls|recounts?|marks?|to lead|planning|record high)\b",
    re.I,
)
_TOLL = re.compile(
    r"\b(?:kill(?:s|ed|ing)?|dead|deaths?|die[sd]?)\D{0,24}?\b(\d{1,3}(?:,\d{3})*|two|three|four|five|six|seven|eight|nine|ten|dozens|scores|hundreds)\b|"
    r"\b(\d{1,3}(?:,\d{3})*|two|three|four|five|six|seven|eight|nine|ten|dozens|scores|hundreds)\b\D{0,18}?\b(?:kill\w*|dead|deaths?|die[sd]?)\b",
    re.I,
)
_WORDNUM = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "dozens": 30, "scores": 40, "hundreds": 200,
}  # fmt: skip


def clean(s: str) -> str:
    s = re.sub(r"<!\[CDATA\[|\]\]>", "", s or "")
    s = re.sub(r"<[^>]+>", " ", html.unescape(s))
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def toll(text: str) -> int | None:
    m = _TOLL.search(text)
    if not m:
        return None
    w = (m.group(1) or m.group(2)).lower()
    n = _WORDNUM.get(w) or int(w.replace(",", ""))
    return n if n < 5000 else None  # cumulative war totals aren't one event


def classify(title: str, summary: str = "") -> tuple[str, float] | None:
    """-> (layer, severity) or None when it isn't something that happened in the world."""
    if _NOISE.search(title):
        return None
    best: tuple[str, float] | None = None
    for layer, rx, sev in RULES:
        if rx.search(title) and (best is None or sev > best[1]):
            best = (layer, sev)
    if best is None:
        return None
    layer, sev = best
    if layer == "conflict" and _ACCIDENT.search(f"{title} {summary}"):
        layer = "disaster"
    if _ACQUISITION.search(title):
        if layer == "naval":
            return None
        sev *= 0.55
    if _HEDGE.search(title):
        sev *= 0.55  # talk about an event, not the event
    n = toll(f"{title}. {summary}")
    if n and layer in ("conflict", "maritime", "unrest", "disaster"):
        sev = min(1.0, sev + (0.05 if n < 5 else 0.12 if n < 20 else 0.2 if n < 100 else 0.3))
    return layer, round(sev, 2)


def slug_title(url: str) -> str:
    """Headline words hidden in an article URL (GDELT gives links, not titles)."""
    path = re.sub(r"^https?://[^/]+", "", url.split("?")[0])
    parts = [re.sub(r"\.(?:html?|php|aspx?|ece|cms)$", "", p) for p in path.split("/")]
    parts = [p for p in parts if p.count("-") + p.count("_") >= 3]
    if not parts:
        return ""
    s = max(parts, key=len)
    s = re.sub(r"[-_]+", " ", s)
    s = re.sub(r"\b(?:[a-f0-9]{6,}|[a-z]*\d{5,}[a-z0-9]*|\d{4} \d{2} \d{2})\b", " ", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    return " ".join(w if w.isdigit() else w[:1].upper() + w[1:] for w in s.split())


def domain(url: str) -> str:
    m = re.match(r"https?://(?:www\.|m\.|amp\.)?([^/:]+)", url or "")
    return m.group(1).lower() if m else ""
