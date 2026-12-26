"""Plain words in, a tool out: "ships off cuba", "show me toulon", "is the us about to hit iran".

People type fast and in lower case. ``proper`` gives known places their capitals back, so the rest of
Oracle can read them; ``route`` picks the one tool a short request obviously wants. No model needed.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .gazetteer import _STOP, gazetteer

# Ordinary words that are also places somewhere.
_ORDINARY = {w.lower() for w in _STOP} | set(
    "ships ship boats planes plane near off show me what is the are any at in on over around of and a to from for how many find look going about happen "
    "happening strike strikes attack invade war real true fake now today picture image photo base port harbor harbour airport coast coastal sea news "
    "big large count latest new old sharp best view see watch check track this that will would does did was were who why when where navy army jets fleet "
    "carrier carriers bomb hit soon planning close up down left right city town island islands bridge river lake fire flood damage changed change been has "
    "have it its there here out all some most more less than with without between you your my i we us can could should do imminent actually really gonna "
    "taking off parked anchored waiting moving under way sure story clip video time date year month week day hours since before after march may".split()
)
_US_AFTER = re.compile(r"\b(?:the\s+)us\b|\bus\s+(?=navy|army|aircraft|military|strikes?|warships?|carriers?|troops|is|was|will|might|may|about|going|plan\w*|attack\w*|invad\w*|hit\w*|bomb\w*|bases?)|\bus$", re.I)


@lru_cache(maxsize=1)
def _known() -> dict[str, str]:
    """lower case -> as written, for countries, seas, bases and cities of 100,000 or more."""
    from .berths import HARBORS

    g = gazetteer()
    out: dict[str, str] = {}
    for i, n in enumerate(g.names):
        k = n.lower()
        if g.pop[i] >= 100_000 and len(k) >= 4 and k not in _ORDINARY:
            out.setdefault(k, n)
    from .gazetteer import _ALIASES, _COUNTRY_WORDS, REGIONS

    for n in [*REGIONS, *_ALIASES, *_COUNTRY_WORDS, *g.countries.values(), *HARBORS]:
        if len(n) >= 3 and n.lower() not in _ORDINARY:
            out[n.lower()] = n
    return out


def proper(q: str) -> str:
    """The question with known place names capitalised. Leaves anything already capitalised alone."""
    q = _US_AFTER.sub(lambda m: m[0].replace("us", "US").replace("Us", "US"), q)
    known = _known()
    toks = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[^\W_][\w'’.\-]*", q)]
    out, last, i = [], 0, 0
    while i < len(toks):
        for n in (5, 4, 3, 2, 1):
            if i + n > len(toks):
                continue
            a, b = toks[i][1], toks[i + n - 1][2]
            raw = q[a:b]
            m = re.match(r"(.*?)((?:['’]s)?[.?!]*)$", raw)
            name = known.get(re.sub(r"\s+", " ", m[1]).lower())
            if name and raw[:1].islower():
                out += [q[last:a], name + m[2]]
                last = b
                i += n
                break
        else:
            i += 1
    return "".join([*out, q[last:]])


_SHIPS = re.compile(r"\b(ships?|vessels?|boats?|tankers?|warships?|hulls?|navy|fleet|sea traffic)\b", re.I)
_OFF = re.compile(r"\b(?:off|near|around|by|at|in|outside|along|through)\s+(?:the\s+)?(?:coasts?\s+of\s+)?", re.I)
_SHOW = re.compile(r"^\s*(?:show(?: me)?|look at|zoom(?: in)?(?: on| to)?|(?:a |the )?(?:sharpest |best |latest |satellite )*(?:picture|image|photo|view|shot|look)s? (?:of|at)|what does|see)\b", re.I)
_PLANES = re.compile(r"\b(planes?|aircraft|jets?|bombers?|fighters?|helicopters?)\b", re.I)
_AIRBASE = re.compile(r"\b(parked|on the ground|apron|air ?base|airport|airfield|air force base|runway)\b", re.I)
_CARS = re.compile(r"\b(cars?|vehicles?|traffic|parking|trucks?)\b", re.I)
_AT = re.compile(r"\b(?:at|in|near)\s+(?:the\s+)?|\bon the ground (?:at|in)\s+", re.I)
_COUNT = re.compile(  # "planes at X", "how many cars are parked in X", not "cars swept away by floods in X"
    r"^\s*(?:how many|any|count|the|all|find|military|us|fighter|parked|are there|there|are)*(?:\s*(?:how many|any|count|the|all|find|military|US|fighter|parked|are there)\s+)*"
    r"(?:planes?|aircraft|jets?|bombers?|fighters?|helicopters?|cars?|vehicles?|traffic|trucks?)\s+(?:(?:are|is|there|parked|waiting|on the ground|right now)\s+)*(?:at|in|near)\b", re.I
)
_NEWS = re.compile(r"^\s*(?:what|tell (?:me|us)|why|when)\b.*\bhappen", re.I)
_SOON = re.compile(
    r"\b(about to|going to|gonna|will|would|might|may|could|planning|plans? to|imminent|real(?:ly)?|true|just talk|bluff\w*|soon|happen\w*|likely|chance|odds|flashpoint|crystal|reports? (?:that|of)|hear(?:ing)?|rumou?rs?)\b",
    re.I,
)
_FORCE = re.compile(r"\b(strikes?|strik(?:e|ing)|attack\w*|invad\w*|invasion|bomb\w*|hit|war|blockade\w*|flashpoint)\b", re.I)


def place_in(q: str) -> str | None:
    """The place a request is about, as something the map tools understand."""
    from .agent import extract_place

    m = re.search(r"(-?\d{1,2}(?:\.\d+)?)\s*,\s*(-?\d{1,3}(?:\.\d+)?)", q)
    if m:
        return f"{m[1]},{m[2]}"
    from .berths import find_harbor

    h = find_harbor(q)
    p = gazetteer().locate(q)
    if h and (p is None or p.kind != "country" and p.name.lower() in h.name.lower()):
        return h.name
    return p.name if p else extract_place(q)


def route(q: str) -> tuple[str, dict] | None:
    """(tool, arguments) for a short request with one obvious answer, else None."""
    from .live.flashpoint import countries_in

    if _NEWS.search(q):
        return None
    q = proper(q)
    named = countries_in(q)
    if _FORCE.search(q) and _SOON.search(q) and named and not re.search(r"\b(kill\w*|yesterday|damage)\b", q, re.I):
        from .live.flashpoint import target

        m = _FORCE.search(q)
        after = [c for i, c in named if i > m.start()]
        cc = target(q) or (after[0] if after else named[-1][1])
        return "flashpoint", {"country": gazetteer().countries.get(cc, cc)}
    where = place_in(q)
    if where and _SHIPS.search(q) and _OFF.search(q) and not re.search(r"\b(uss|carriers?|cvn|destroyers?|dark|silent|ais)\b", q, re.I):
        return "sweep_ships", {"where": where}
    cars = {"cars": True} if _CARS.search(q) else {}
    if m := _SHOW.search(q):  # "tokyo station" is more than Tokyo: keep every word
        rest = q[m.end() :]
    elif _COUNT.search(q) and (cars or _AIRBASE.search(q)) and (m := _AT.search(q)):  # the planes aren't in the city centre
        rest = q[m.end() :]
    else:
        return None
    if m := cars and _AT.search(rest):  # "the traffic in Tokyo"
        rest = rest[m.end() :]
    rest = re.sub(r"^\s*(?:the\s+)?|\s*\b(?:right now|now|today|please)\b|[\s?.!]+$", "", rest, flags=re.I)
    if where and (not rest or where[:1] in "-0123456789" or "naval" in where.lower()):
        rest = where
    return ("sharpest_look", cars | {"where": rest}) if rest else None


__all__ = ["place_in", "proper", "route"]
