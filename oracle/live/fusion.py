"""Fusion: thousands of signals in, a short ranked list of situations out.

1. Stories. Fifty outlets write up the same strike with different words and pin it to
   three different cities. Headlines are clustered by meaning-bearing words (TF-IDF),
   syndicated copies are counted once, and the outlets *vote* on the location, with a
   capital city discounted when it is only the dateline ("Afghan officials say...").
2. Corroboration. Physical sensors that nobody edits are matched to each story in space
   and time: new heat seen from orbit, aircraft losing GPS, networks going dark, an
   earthquake, military aircraft. Being near in space and time is evidence, not proof, and
   it is worded that way.
3. Surprise. A strike in a place with ten a day is grim but expected; the first one in a
   quiet province is news. Each place's own recent rate (Gamma-Poisson, so quiet places
   need little to stand out and noisy ones a lot) gives a probability of seeing this much.
4. Rank = severity x confidence x surprise x freshness. Every factor is kept and shown.
"""

from __future__ import annotations

import functools
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from ..gazetteer import distance_km, gazetteer, near
from .model import LAYERS, Signal, now, sid

REPORTS = {"news", "gdelt"}
WINDOW_H = 60.0
HALF_LIFE_H = {"conflict": 16, "maritime": 24, "unrest": 24, "quake": 20, "storm": 36, "flood": 48, "volcano": 72, "disaster": 24,
               "outage": 14, "jamming": 40, "fire": 20, "naval": 96, "air": 5, "launch": 10, "space": 12}  # fmt: skip
_STOP = set(
    "the a an of in on at to for and or as by with from after before over under into amid near is are was were be been has have had its his her "
    "their it this that say says said saying new more least people kill kills killed killing dead death deaths injure injured injures attack "
    "attacks report reports reported official officials news live update updates day days hour hours year years week video watch why how what "
    "who when not no than less ahead latest two three four five six seven eight nine ten dozens hundreds several many some first over all off "
    "out up down against between during while other another mideast world government state military forces force army".split()
)


@dataclass
class Situation:
    id: str
    layer: str
    title: str
    lat: float
    lon: float
    radius_km: float
    place: str
    country: str
    first: datetime
    last: datetime
    severity: float
    confidence: float
    surprise: float
    score: float
    reports: list[dict] = field(default_factory=list)
    sensors: list[dict] = field(default_factory=list)
    outlets: int = 0
    independent: int = 0
    why: str = ""
    toll: int | None = None
    members: list[str] = field(default_factory=list)
    imagery: dict | None = None  # filled in by cueing
    doubt: dict | None = None  # filled in by the Skeptic

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["first"], d["last"] = self.first.isoformat(timespec="minutes"), self.last.isoformat(timespec="minutes")
        for k in ("lat", "lon"):
            d[k] = round(d[k], 4)
        for k in ("severity", "confidence", "surprise", "score", "radius_km"):
            d[k] = round(d[k], 3)
        d["label"] = LAYERS.get(self.layer, (self.layer,))[0]
        return d


# --------------------------------------------------------------------------- stories


def _stem(w: str) -> str:
    for suf in ("ings", "ing", "ies", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def tokens(text: str) -> list[str]:
    ws = re.findall(r"[a-z][a-z'’]+|\d{2,}", text.lower().replace("’s", "").replace("'s", ""))
    return [_stem(w) for w in ws if w not in _STOP and len(w) > 2]


@dataclass
class Story:
    items: list[Signal]
    layer: str = ""
    lat: float = 0.0
    lon: float = 0.0
    radius_km: float = 50.0
    place: str = ""
    country: str = ""


def stories(reps: list[Signal]) -> list[Story]:
    if not reps:
        return []
    reps = sorted(reps, key=lambda s: (-s.trust, s.time))
    docs = [Counter(tokens(s.title)) for s in reps]
    df = Counter(t for d in docs for t in d)
    n = len(docs)
    vocab: dict[str, int] = {t: i for i, t in enumerate(df)}
    idf = np.array([math.log(1 + n / df[t]) for t in vocab])
    clusters: list[dict] = []
    post: dict[int, list[int]] = defaultdict(list)  # term -> clusters containing it
    for s, d in zip(reps, docs, strict=True):
        names = {p.country or p.name for p in _places(s.title)}
        vec = {vocab[t]: (1 + math.log(c)) * idf[vocab[t]] for t, c in d.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vec = {k: v / norm for k, v in vec.items()}
        cand = Counter()
        for k, v in vec.items():
            for c in post[k]:
                cand[c] += v * clusters[c]["vec"].get(k, 0) / clusters[c]["norm"]
        best, score = None, 0.0
        for c, sim in cand.most_common(12):
            cl = clusters[c]
            if abs((s.time - cl["t"]).total_seconds()) > 40 * 3600 or not _kin(s.layer, cl["layer"]):
                continue
            far = distance_km(s.lat, s.lon, cl["lat"], cl["lon"]) - s.radius_km - cl["r"]
            if far > 1500:
                continue
            # Close in space, a little shared wording is enough; far apart, it must match well,
            # unless both name the same two countries: "Pakistani strikes" + "Afghan officials"
            # is one story wherever each outlet pinned it.
            pair = len(names & cl["names"]) >= 2
            need = 0.16 if far < 30 else 0.2 if pair else 0.28 if far < 350 else 0.42
            if sim >= need and sim - need > score - 0.0001:
                best, score = c, sim - need
        if best is None:
            clusters.append({"items": [s], "vec": dict(vec), "norm": 1.0, "t": s.time, "layer": s.layer, "lat": s.lat, "lon": s.lon, "r": min(s.radius_km, 400),
                             "names": set(names)})  # fmt: skip
            best = len(clusters) - 1
        else:
            cl = clusters[best]
            cl["items"].append(s)
            if len(cl["names"]) < 2:
                cl["names"] |= names
            for k, v in vec.items():
                cl["vec"][k] = cl["vec"].get(k, 0) + v
            cl["norm"] = math.sqrt(sum(v * v for v in cl["vec"].values()))
            cl["t"] = max(cl["t"], s.time)
        for k in vec:
            if best not in post[k]:
                post[k].append(best)
    return [_place(Story(c["items"])) for c in clusters]


@functools.lru_cache(maxsize=20_000)
def _places(title: str) -> tuple:
    return tuple(gazetteer().geoparse(title, limit=6))


@functools.lru_cache(maxsize=1)
def _capitals() -> frozenset:
    g = gazetteer()
    return frozenset(g.names[i].lower() for i in g.capital.values())


def _kin(a: str, b: str) -> bool:
    return (
        a == b
        or {a, b} <= {"conflict", "maritime", "naval"}
        or {a, b} <= {"conflict", "unrest"}
        or {a, b} <= {"disaster", "quake", "flood", "storm"}
    )


def _place(st: Story) -> Story:
    """The outlets vote on where it happened; precise and trusted votes count for more."""
    st.layer = max(Counter(s.layer for s in st.items).items(), key=lambda kv: kv[1])[0]
    at = Counter(p.name.lower() for s in st.items for p in _places(s.title) if p.role == "at")
    votes: list[tuple[float, Signal]] = []
    text = " ".join(s.title.lower() for s in st.items)
    for s in st.items:
        w = s.trust / (1 + s.radius_km / 40) ** 0.7
        name = s.place.split(",")[0].lower()
        # GDELT pins a story to the capital it was filed from; only trust that if headlines say so.
        if s.source == "gdelt" and name and name not in text and s.radius_km <= 20:
            w *= 0.35
        elif name in _capitals() and at[name] < max(1, 0.15 * len(st.items)):
            w *= 0.4  # "Kabul says..." is a dateline, not a target
        votes.append((w, s))
    # Which country do the headlines say it happened in? Pins elsewhere lose.
    said = Counter(
        p.country or p.name
        for s in st.items
        for p in _places(s.title)
        if p.role == "at" and p.kind in ("city", "country", "region", "base")
    )
    said_in, n_said = said.most_common(1)[0] if said else ("", 0)
    if n_said >= 2 and n_said >= 0.6 * sum(said.values()):
        votes = [(w * (1.0 if said_in in (s.country, s.place) or said_in in s.place else 0.12), s) for w, s in votes]
    best, bw = votes[0][1], -1.0
    for _, s in votes:
        support = sum(w for w, o in votes if distance_km(s.lat, s.lon, o.lat, o.lon) <= 60 + min(s.radius_km, 60))
        support *= 1 / (1 + s.radius_km / 250)
        if support > bw:
            best, bw = s, support
    st.lat, st.lon, st.radius_km = best.lat, best.lon, best.radius_km
    st.place, st.country = best.place, best.country
    if best.source == "gdelt" and st.radius_km <= 40 and best.place.split(",")[0].lower() not in text:
        st.place, st.country = near(round(st.lat, 2), round(st.lon, 2))
    elif st.country and st.country not in st.place and st.radius_km < 100:
        st.place = f"{st.place}, {st.country}"
    return st


# --------------------------------------------------------------------------- baseline


class Baseline:
    """How often does each ~4 degree neighbourhood make this kind of news?"""

    def __init__(self) -> None:
        self.counts: dict[tuple, float] = {}
        self.days = 0.0

    @staticmethod
    def cell(lat: float, lon: float) -> tuple[int, int]:
        return round(lat / 4), round(lon / 4)

    def fit(self, past: list[Signal], days: float) -> None:
        c: dict[tuple, set] = defaultdict(set)
        for s in past:
            fam = "conflict" if s.layer in ("maritime", "naval") else s.layer
            c[(fam, *self.cell(s.lat, s.lon))].add((s.time.date(), " ".join(sorted(set(tokens(s.title)))[:4])))
        self.counts, self.days = {k: float(len(v)) for k, v in c.items()}, max(days, 0.0)

    def surprise(self, layer: str, lat: float, lon: float, seen: int) -> float:
        """0-1: how unusual ``seen`` independent reports in a day are for this place."""
        if self.days < 1:
            return 0.5  # nothing learned yet: neither usual nor unusual
        fam = "conflict" if layer in ("maritime", "naval") else layer
        a0, b0 = 0.4, 1.0  # weak prior: most places are quiet
        a = a0 + sum(self.counts.get((fam, i, j), 0) * (1.0 if (i, j) == self.cell(lat, lon) else 0.25)
                     for i, j in _around(self.cell(lat, lon)))  # fmt: skip
        b = b0 + self.days
        # P(X >= seen) under the Gamma-Poisson (negative binomial) predictive for one day.
        p = b / (b + 1.0)
        cdf, term = 0.0, p**a
        for k in range(max(seen, 1)):
            cdf += term
            term *= (a + k) / (k + 1) * (1 - p)
        tail = max(1.0 - cdf, 1e-6)
        return float(np.clip(-math.log10(tail) / 3.0, 0, 1))


def _around(c: tuple[int, int]) -> list[tuple[int, int]]:
    return [(c[0] + i, c[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1)]


# --------------------------------------------------------------------------- situations


def _independent(items: list[Signal]) -> int:
    """Outlets that wrote their own story. Wire copy on forty sites is one report."""
    seen: list[set] = []
    for s in items:
        t = set(tokens(s.title))
        if not any(len(t & o) >= 0.7 * max(min(len(t), len(o)), 1) for o in seen):
            seen.append(t)
    return max(1, min(len(seen), len({s.attrs.get("outlet") or s.source for s in items})))


def fuse(signals: list[Signal], baseline: Baseline | None = None, heat=None, mil: list[dict] | None = None, jam: list[dict] | None = None,
         at: datetime | None = None) -> list[Situation]:  # fmt: skip
    at = at or now()
    baseline = baseline or Baseline()
    since = at - timedelta(hours=WINDOW_H)
    fresh = [s for s in signals if since <= s.time <= at + timedelta(hours=1)]
    reps = [s for s in fresh if s.source in REPORTS]
    phys = [s for s in fresh if s.source not in REPORTS and s.layer not in ("launch", "naval")]
    out: list[Situation] = []
    used: set[str] = set()
    for st in stories(reps):
        ind = _independent(st.items)
        top = max(st.items, key=lambda s: s.severity * (0.6 + s.trust))
        sev = float(np.average([s.severity for s in st.items], weights=[s.trust**2 for s in st.items]) * 0.5 + top.severity * 0.5)
        sensors = _corroborate(st, phys, heat, mil or [], jam or [], used)
        p_rep = 1.0
        for k, s in enumerate(sorted(st.items, key=lambda s: -s.trust)[: ind + 1][:6]):
            p_rep *= 1 - 0.62 * s.trust * 0.75**k
        p_not = p_rep
        for x in sensors:
            p_not *= 1 - x["weight"]
        first, last = min(s.time for s in st.items), max(s.time for s in st.items)
        recent = [s for s in st.items if s.time > at - timedelta(hours=24)]
        sur = baseline.surprise(st.layer, st.lat, st.lon, _independent(recent) if recent else 1)
        titled = _headline(st)
        tolls = [s.attrs.get("toll") for s in st.items if s.attrs.get("toll")]
        out.append(
            _finish(
                Situation(
                    sid("sit", *sorted(s.id for s in st.items)[:1]), st.layer, titled.title, st.lat, st.lon, st.radius_km, st.place, st.country,
                    first, last, min(sev, 1.0), 1 - p_not, sur, 0.0,
                    [{"title": s.title, "outlet": s.attrs.get("outlet") or s.source, "url": s.url, "time": s.time.isoformat(timespec="minutes"),
                      "summary": s.attrs.get("summary", "")} for s in sorted(st.items, key=lambda s: (-s.trust, -s.time.timestamp()))[:14]],
                    sensors, len({s.attrs.get("outlet") or s.source for s in st.items}), ind, toll=max(set(tolls), key=tolls.count) if tolls else None,
                    members=[s.id for s in st.items],
                ),
                at,
                baseline.days,
            )
        )  # fmt: skip
    out += _physical(phys, used, baseline, at)
    out = [s for s in out if s.score >= 0.02]
    return _dedupe(sorted(out, key=lambda s: -s.score))


def _headline(st: Story) -> Signal:
    """Prefer a trusted newsroom's own words, and one that isn't a question or a live blog."""

    def key(s: Signal):
        t = s.title
        bad = "?" in t or t.lower().startswith(("live", "watch", "what", "why", "how", "video")) or len(t) < 25
        return (s.severity * (0.5 + s.trust) - 0.5 * bad - 0.15 * (len(t) > 120), s.time.timestamp())

    return max(st.items, key=key)


def _corroborate(st: Story, phys: list[Signal], heat, mil: list[dict], jam: list[dict], used: set[str]) -> list[dict]:
    out = []
    t0, t1 = min(s.time for s in st.items), max(s.time for s in st.items)
    precise = st.radius_km <= 60
    violent = st.layer in ("conflict", "maritime")
    reach = min(max(st.radius_km, 15), 40)
    if heat is not None and precise and (violent or st.layer in ("disaster", "fire")):
        hits = heat.near(st.lat, st.lon, reach, t0 - timedelta(hours=18), t1 + timedelta(hours=6))
        if hits:
            total = sum(h["frp_mw"] for h in hits)
            # Farm burning is everywhere: a lone faint pixel proves little.
            w = float(np.clip(0.06 + 0.12 * math.log10(1 + total / 10) + 0.02 * min(len(hits), 5), 0.05, 0.4))
            out.append({"kind": "heat", "weight": round(w, 2), "text": f"{len(hits)} new hot spot{'s' * (len(hits) > 1)} from orbit within {reach:.0f} km "
                        f"(strongest {hits[0]['frp_mw']:.0f} MW, not burning on earlier days)", "points": hits[:12]})  # fmt: skip
    for s in phys:
        d = distance_km(st.lat, st.lon, s.lat, s.lon)
        gap = abs((s.time - t0).total_seconds()) / 3600
        if (
            s.layer == "outage"
            and s.country
            and s.country == (st.country or st.place)
            and gap < 30
            and st.layer in ("conflict", "unrest", "disaster", "storm")
        ):
            out.append({"kind": "outage", "weight": 0.1, "text": f"{s.title}; country-wide, may be unrelated", "id": s.id})
            used.add(s.id)
        elif s.layer in ("quake", "storm", "flood", "volcano") and st.layer in ("disaster", "quake", "storm", "flood", "volcano"):
            if d < max(s.radius_km, st.radius_km, 60) + 80 and gap < 48:
                out.append(
                    {"kind": s.layer, "weight": 0.9 if s.source in ("usgs", "gdacs") else 0.6, "text": s.title, "id": s.id}
                )
                used.add(s.id)
    if violent and precise and jam:
        bad = [c for c in jam if c["share"] > 0.1 and distance_km(st.lat, st.lon, c["lat"], c["lon"]) < 120]
        if len(bad) >= 2:
            out.append(
                {
                    "kind": "jamming",
                    "weight": 0.1,
                    "text": f"Aircraft within 120 km were losing GPS accuracy ({sum(c['bad'] for c in bad)} affected)",
                }
            )
    if violent and mil:
        ac = [a for a in mil if a["role"] in ("tanker", "surveillance", "bomber", "fighter") and not a["ground"]
              and distance_km(st.lat, st.lon, a["lat"], a["lon"]) < 350]  # fmt: skip
        if ac:
            names = ", ".join(sorted({f"{a['type']} {a['role']}" for a in ac})[:3])
            out.append(
                {
                    "kind": "air",
                    "weight": 0.06,
                    "text": f"{len(ac)} military aircraft within 350 km now ({names})",
                    "aircraft": [a["id"] for a in ac[:8]],
                }
            )
    return out


def _physical(phys: list[Signal], used: set[str], baseline: Baseline, at: datetime) -> list[Situation]:
    """Things only sensors noticed, plus sensors confirming each other."""
    out: list[Situation] = []
    rest = sorted((s for s in phys if s.id not in used), key=lambda s: -s.severity)
    done: set[str] = set()
    for s in rest:
        if s.id in done or s.severity < 0.28:
            continue
        group = [s]
        for o in rest:
            if o.id == s.id or o.id in done:
                continue
            if _kin(s.layer, o.layer) or s.layer == o.layer:
                if (
                    distance_km(s.lat, s.lon, o.lat, o.lon) < max(s.radius_km, o.radius_km) + 40
                    and abs((s.time - o.time).total_seconds()) < 60 * 3600
                ):
                    group.append(o)
        done |= {g.id for g in group}
        where, country = (s.place, s.country) if s.place else near(round(s.lat, 2), round(s.lon, 2))
        srcs = {g.source for g in group}
        p_not = math.prod(1 - max(g.trust for g in group if g.source == src) * 0.9 for src in srcs)
        sur = {"fire": 0.35, "volcano": 0.35}.get(s.layer, s.attrs.get("surprise", 0.6))
        out.append(
            _finish(
                Situation(sid("sit", s.id), s.layer, s.title, s.lat, s.lon, s.radius_km, where, country, min(g.time for g in group),
                          max(g.time for g in group), s.severity, 1 - p_not, sur, 0.0,
                          [], [{"kind": g.layer, "weight": round(g.trust, 2), "text": g.title, "id": g.id, "url": g.url, "source": g.source} for g in group[:8]],
                          0, 0, members=[g.id for g in group]),
                at,
            )
        )  # fmt: skip
    return out


def _finish(s: Situation, at: datetime, days: float = 99) -> Situation:
    age = max((at - s.last).total_seconds() / 3600, 0)
    fresh = 0.5 ** (age / HALF_LIFE_H.get(s.layer, 24))
    vague = 1 / (1 + max(s.radius_km - 150, 0) / 900)  # "the Caribbean" can't be watched
    s.score = float(s.severity * (0.35 + 0.65 * s.confidence) * (0.6 + 0.55 * s.surprise) * fresh * (0.6 + 0.4 * vague))
    bits = []
    if s.outlets:
        bits.append(f"{s.outlets} outlet{'s' * (s.outlets > 1)}, {s.independent} independent")
    kinds = {x["kind"] for x in s.sensors}
    if s.reports and kinds:
        bits.append("supported by " + ", ".join(sorted({"heat": "new heat from orbit", "outage": "an internet outage in the country", "jamming": "GPS interference",
                    "air": "military aircraft nearby"}.get(k, k) for k in kinds)))  # fmt: skip
    if s.reports and days < 3:
        pass  # too little history to call anything usual or unusual
    elif s.surprise >= 0.6:
        bits.append("unusual for this place")
    elif s.reports and s.surprise < 0.25:
        bits.append("common for this place")
    s.why = "; ".join(bits)
    return s


def _overlap(a: Situation, b: Situation) -> bool:
    """Do two titles share a word that isn't just the place name?"""
    here = set(tokens(f"{a.place} {b.place} {a.country} {b.country}"))
    return bool((set(tokens(a.title)) & set(tokens(b.title))) - here)


def _dedupe(sits: list[Situation]) -> list[Situation]:
    """Near-identical neighbours (same kind, same spot, same day) fold into the stronger one."""
    keep: list[Situation] = []
    for s in sits:
        host = next(
            (k for k in keep if (s.layer == k.layer or _kin(s.layer, k.layer) and _overlap(s, k)) and s.reports and k.reports and max(s.radius_km, k.radius_km) < 120
             and distance_km(s.lat, s.lon, k.lat, k.lon) < 25 and abs((s.last - k.last).total_seconds()) < 20 * 3600), None)  # fmt: skip
        if host is None:
            keep.append(s)
            continue
        host.members += s.members
        had = {r["outlet"] for r in host.reports}
        host.reports = (host.reports + s.reports)[:20]
        # Only outlets the host didn't have yet: two stories in one city must not confirm each other.
        host.outlets += len({r["outlet"] for r in s.reports} - had)
        host.first = min(host.first, s.first)
    return keep


def stabilise(new: list[Situation], old: dict[str, set[str]]) -> list[Situation]:
    """Keep a situation's id while its story grows, so a link or an alert stays valid."""
    taken: set[str] = set()
    for s in new:
        mine = set(s.members)
        best = max(((len(mine & m), k) for k, m in old.items() if k not in taken), default=(0, ""))
        if best[0] >= 1 and best[0] >= 0.3 * min(len(mine), len(old[best[1]])):
            s.id = best[1]
        taken.add(s.id)
    return new
