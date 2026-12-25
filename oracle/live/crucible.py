"""Crucible: Oracle writes its own rules about the world, bets on them, and drops the ones that lose.

Every quarter it searches everything it has recorded for rules of one shape:

    when SENSE A at PLACE A is unusually high this week, SENSE B at PLACE B is more likely to be
    unusually high next week (or the week after) than PLACE B's own habits already say

The best few are written down before the future arrives. From then on each one bets, every week its
condition holds, against the plain forecast. A bet that pays multiplies its score, a bad one shrinks it.
Under pure luck a score only passes 20 one time in 20, whenever you look; that is what the bar means.
Rules past the bar are kept and get "children" (a neighbouring delay, a stricter trigger); rules that
sink or stall for a year are dropped. Nothing is ever judged on the weeks it was found in.

The search looks at tens of thousands of pairs, so it will fool itself sometimes. How often is measured,
not assumed: the whole loop is also run on histories where causes are slid in time against effects.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from ..config import CACHE_DIR
from .history import GROUPS, HOTSPOTS

PACK = Path(__file__).resolve().parent.parent / "data" / "crucible.json"
STATE = CACHE_DIR / "crucible.json"
BURN = 78  # weeks of history before the first rules
EVERY = 13  # weeks between births
BIRTHS = 40
BAR, SINK, LIFE = 20.0, 0.2, 52
SIZES = (0.4, 0.8, 1.2)  # how strong a rule may be, in log-odds; its score is the average of the three bets
MIN_FIRES = 8
LUCK = 0.45  # share of kept rules that shuffled history produces too: every rule's push is cut by it
SENSE_NAMES = {
    "fight": "fighting in the news", "threat": "threats in the news", "posture": "military posturing in the news", "cold": "broken relations in the news",
    "jam": "GPS jamming", "outage": "internet outages", "ships": "fewer ships", "deaths": "deaths",
}  # fmt: skip
LATE = {"deaths": 8, "ships": 1}  # weeks until a week's value is published
ANCHOR = date(2026, 12, 23)  # weeks end on this weekday


@dataclass
class Series:
    sense: str
    place: str
    values: np.ndarray  # per week, higher = more unusual; NaN when unknown

    @property
    def key(self) -> str:
        return f"{self.sense}:{self.place}"


@dataclass
class Rule:
    cause: str
    effect: str
    lag: int
    strict: bool  # needs the top tenth, not the top fifth
    born: int  # week number
    seen: float  # how strong it looked in the past it was found in
    sign: int = 1
    parent: str = ""
    legs: list[float] = field(default_factory=lambda: [0.0] * len(SIZES))  # log score of each bet size
    fires: int = 0
    hits: int = 0
    expected: float = 0.0
    state: str = "on trial"  # kept, dropped
    kept_at: int | None = None
    after: list[float] = field(default_factory=lambda: [0, 0, 0.0, 0.0])  # fires, hits, expected, score since being kept

    @property
    def key(self) -> str:
        return f"{self.cause}>{self.effect}+{self.lag}{'!' if self.strict else ''}"

    @property
    def score(self) -> float:
        return float(np.mean(np.exp(np.clip(self.legs, -50, 50))))

    @property
    def push(self) -> float:
        """How far this rule should move a forecast, in log-odds: its bets averaged by how well each has
        paid, with even odds from the start that it is worth nothing."""
        w = np.exp(np.clip(self.legs, -50, 50))
        return self.sign * (1 - LUCK) * float(np.dot(w, SIZES) / (w.sum() + len(SIZES)))


# ---- the weekly world ------------------------------------------------------------------------


def weekly(h: dict, straits: dict | None = None) -> tuple[list[str], list[Series]]:
    """Seven-day blocks, ending on the last full day. `h` is Tripwire's history, `straits` PortWatch's."""
    from . import tripwire as T

    p = T.Panel.build(h["days"], h["news"], h["jam"], h["out"], h["ships"], h["dead"])
    tail = (date.fromisoformat(p.days[-1]) - ANCHOR).days % 7
    last = len(p.days) - tail  # drop the running week
    n = last // 7
    cut = last - 7 * n
    ends = p.days[cut + 6 : last : 7]

    def wk(a: np.ndarray) -> np.ndarray:
        a = a[cut:last].reshape(n, 7, -1)
        ok = np.isfinite(a).sum(1)
        with np.errstate(invalid="ignore"):
            return np.where(ok >= 4, np.nansum(a, 1) / np.maximum(ok, 1), np.nan)

    words, jam, out, dead = np.log1p(p.words), np.sqrt(np.clip(p.jam, 0, 1)), np.log1p(p.out), p.dead.copy()
    known = h.get("dead_until", p.days[-1])
    dead[np.array([d > known for d in p.days])] = np.nan
    s = []
    for k, place in enumerate(T.KEYS):
        for g, name in enumerate(GROUPS):
            if name in SENSE_NAMES:
                s.append(Series(name, place, wk(words[:, k, g])[:, 0]))
        s += [
            Series("jam", place, wk(jam[:, k])[:, 0]),
            Series("outage", place, wk(out[:, k])[:, 0]),
            Series("deaths", place, np.log1p(wk(dead[:, k])[:, 0])),
        ]
    if straits:
        d0 = date.fromisoformat(straits["first"])
        for name, v in straits["straits"].items():
            a = np.array(v["all"] if isinstance(v, dict) else v, float)
            x = np.full(n, np.nan)
            for i, e in enumerate(ends):
                j = (date.fromisoformat(e) - d0).days + 1
                if 7 <= j <= len(a) and np.isfinite(a[j - 7 : j]).sum() >= 4:
                    x[i] = -np.nanmean(a[j - 7 : j])
            s.append(Series("ships", name, x))
    return ends, s


def unusual(v: np.ndarray, top: float, back: int = 52) -> np.ndarray:
    """Weeks x series: 1 when a week is in the top share of the year before it, 0 when not, NaN when that can't be said."""
    v = v.reshape(len(v), -1)
    out = np.full(v.shape, np.nan)
    for t in range(20, len(v)):
        past = v[max(0, t - back) : t]
        have = np.isfinite(past).sum(0)
        ok = np.flatnonzero((have >= 20) & np.isfinite(v[t]))
        if len(ok):
            s = np.sort(past[:, ok], axis=0)  # unknown weeks sort to the end
            at = (have[ok] - 1) * (1 - top)
            lo, c = at.astype(int), np.arange(len(ok))
            q = s[lo, c] + (at - lo) * (s[np.minimum(lo + 1, have[ok] - 1), c] - s[lo, c])
            out[t, ok] = (v[t, ok] > q) & (v[t, ok] > s[0])
    return out


def habits(y: np.ndarray, lag: int = 1) -> np.ndarray:
    """The plain forecast, `lag` weeks ahead, from this series alone and its past only.

    It knows whether the thing was happening in the last two known weeks and how often in the last ten,
    because crises last: a rule must beat "it is already going on"."""
    n, m = y.shape
    p = np.full((n, m), np.nan)
    hit, cnt = np.zeros((12, m)), np.zeros((12, m))
    cols, z = np.arange(m), np.nan_to_num(y)
    for t in range(n):
        base = (hit.sum(0) + 2) / (cnt.sum(0) + 10)
        a = z[t - lag] if t >= lag else np.zeros(m)
        b = z[t - lag - 1] if t > lag else np.zeros(m)
        r = z[max(0, t - lag - 9) : max(0, t - lag + 1)].sum(0)
        k = (a * 2 + b + 4 * np.digitize(r, [2, 5])).astype(int)
        p[t] = (hit[k, cols] + 6 * base) / (cnt[k, cols] + 6)
        ok = np.isfinite(y[t])
        hit[k[ok], cols[ok]] += y[t, ok]  # settled only after the forecast above was made
        cnt[k[ok], cols[ok]] += 1
    return np.clip(p, 0.02, 0.9)


class World:
    """All senses as weekly yes/no flags, plus the plain forecast one and two weeks ahead."""

    def __init__(self, series: list[Series], slide: int = 0):
        self.keys = [s.key for s in series]
        self.at = {k: i for i, k in enumerate(self.keys)}
        raw = np.column_stack([s.values for s in series])
        self.y = unusual(raw, 0.2)
        self.hard = unusual(raw, 0.1)
        self.n, self.m = self.y.shape
        self.x = {False: self.y, True: self.hard}
        if slide:  # the control: causes slid in time, all together, so only the link to effects is broken
            self.x = {k: np.vstack([v[:20], np.roll(v[20:], slide, 0)]) for k, v in self.x.items()}
        self.p = {lag: habits(self.y, lag) for lag in (1, 2)}
        self.late = np.array([LATE.get(k.split(":")[0], 0) for k in self.keys])

    def ahead(self, t: int, lag: int) -> np.ndarray:
        """The plain forecast for week t, also when t is still in the future."""
        if t < self.n:
            return self.p[lag][t]
        k = t - self.n + 1
        return habits(np.vstack([self.y, np.full((k, self.m), np.nan)]), lag)[t]

    def search(self, now: int, lag: int, strict: bool, first: int = 24) -> np.ndarray:
        """How strongly each cause (row) went with each effect (column) up to week `now`, as a z-score."""
        x = np.nan_to_num(self.x[strict][first : now - lag + 1])
        y, p = self.y[first + lag : now + 1], self.p[lag][first + lag : now + 1]
        ok = np.isfinite(y)
        for j in np.flatnonzero(self.late):  # not published yet
            ok[max(0, len(ok) - self.late[j]) :, j] = False
        r, v = np.where(ok, y - p, 0.0), np.where(ok, p * (1 - p), 0.0)
        r = r - np.where(ok, r.sum(0) / np.maximum(ok.sum(0), 1), 0.0)  # the plain forecast's own bias is not a discovery
        z = (x.T @ r) / np.sqrt(np.maximum(x.T @ v, 1e-9))
        z[(x.T @ ok) < MIN_FIRES] = 0
        np.fill_diagonal(z, 0)
        return z


# ---- the loop --------------------------------------------------------------------------------


def births(w: World, now: int, rules: dict[str, Rule], n: int = BIRTHS) -> list[Rule]:
    """New rules from the past only: children of the kept ones first, then the strongest unseen pairs."""
    z = {(lag, s): w.search(now, lag, s) for lag in (1, 2) for s in (False, True)}
    out: list[Rule] = []

    def add(i: int, j: int, lag: int, s: bool, parent: str = "") -> None:
        v = float(z[lag, s][i, j])
        r = Rule(w.keys[i], w.keys[j], lag, s, now, round(v, 2), 1 if v > 0 else -1, parent)
        if r.key not in rules and r.key not in {o.key for o in out} and abs(v) > 1.5:
            out.append(r)

    for k in [r for r in rules.values() if r.state == "kept" and r.kept_at is not None and now - r.kept_at <= EVERY]:
        i, j = w.at[k.cause], w.at[k.effect]
        add(i, j, 3 - k.lag, k.strict, k.key)
        add(i, j, k.lag, not k.strict, k.key)
    pool = np.stack([np.abs(z[a]) for a in z])
    per: dict[str, int] = {}
    for f in np.argsort(-pool, axis=None)[:4000]:
        if len(out) >= n:
            break
        q, i, j = np.unravel_index(int(f), pool.shape)
        e = w.keys[j]
        if per.get(e, 0) < 3:  # no effect may crowd out the rest
            before = len(out)
            add(int(i), int(j), *list(z)[q])
            per[e] = per.get(e, 0) + len(out) - before
    return out[:n]


def bet(w: World, r: Rule, t: int) -> None:
    """At week t, settle one rule for the newest effect week whose outcome is out by now."""
    now, t = t, t - int(w.late[w.at[r.effect]])
    if t - r.lag < r.born or t >= w.n:
        return
    x, y, p = w.x[r.strict][t - r.lag, w.at[r.cause]], w.y[t, w.at[r.effect]], w.p[r.lag][t, w.at[r.effect]]
    if not (x == 1 and np.isfinite(y)):
        return
    lo, was = math.log(p / (1 - p)), r.score
    for k, s in enumerate(SIZES):
        q = 1 / (1 + math.exp(-(lo + r.sign * s)))
        r.legs[k] += math.log(q / p if y else (1 - q) / (1 - p))
    r.fires, r.hits, r.expected = r.fires + 1, r.hits + int(y), r.expected + float(p)
    if r.state == "kept":
        r.after = [r.after[0] + 1, r.after[1] + int(y), r.after[2] + float(p), r.after[3] + math.log(r.score / was)]
        if r.score < BAR / 10:
            r.state = "dropped"
    elif r.score >= BAR:
        r.state, r.kept_at = "kept", now
    elif r.score <= SINK or (now - r.born >= LIFE and r.score < 3):
        r.state = "dropped"


def forecast(w: World, rules: dict[str, Rule], t: int, known: int | None = None) -> dict[str, dict]:
    """For effect week t: the plain chance, and the chance once every kept rule whose condition held has spoken."""
    out: dict[str, dict] = {}
    for r in rules.values():
        c = t - r.lag
        if w.late[w.at[r.cause]] >= r.lag:
            continue  # the condition is published too late to act on
        if r.state != "kept" or r.kept_at is None or r.kept_at >= t or c >= w.n or (known is not None and c > known):
            continue
        if w.x[r.strict][c, w.at[r.cause]] == 1:
            out.setdefault(r.effect, {"rules": []})["rules"].append(r)
    for e, d in out.items():
        d["plain"] = min(float(w.ahead(t, r.lag)[w.at[e]]) for r in d["rules"][:1])
        shift = float(np.mean([r.push for r in d["rules"]]))  # rules overlap, so they are averaged, not added
        d["chance"] = 1 / (1 + math.exp(-(math.log(d["plain"] / (1 - d["plain"])) + shift)))
    return out


def run(
    w: World, start: int = BURN, end: int | None = None, rules: dict[str, Rule] | None = None, log: list | None = None
) -> dict[str, Rule]:
    rules = {} if rules is None else rules
    for t in range(start, end or w.n):
        for e, d in forecast(w, rules, t).items() if log is not None else ():
            y = w.y[t, w.at[e]]
            if np.isfinite(y):
                log.append((t, e, d["plain"], d["chance"], int(y)))  # made before any of week t is settled
        for r in rules.values():
            if r.state != "dropped":
                bet(w, r, t)
        if (t - start) % EVERY == 0:
            for r in births(w, t, rules):
                rules[r.key] = r
    return rules


def gain(log: list) -> dict:
    """Did the kept rules make forecasts better? Positive = better than the plain forecast."""
    if not log:
        return {"forecasts": 0}
    a = np.array([x[2:] for x in log], float)
    p, q, y = a.T
    ll = lambda f: np.where(y == 1, np.log(f), np.log(1 - f))  # noqa: E731
    return {
        "forecasts": len(a), "happened": round(float(y.mean()), 3), "plain_said": round(float(p.mean()), 3), "oracle_said": round(float(q.mean()), 3),
        "brier_gain": round(float(1 - ((q - y) ** 2).mean() / ((p - y) ** 2).mean()), 4), "log_gain": round(float((ll(q) - ll(p)).sum()), 2),
    }  # fmt: skip


def tally(rules: dict[str, Rule]) -> dict:
    k = [r for r in rules.values() if r.kept_at is not None]
    f, h, e, s = (sum(r.after[i] for r in k) for i in range(4))
    return {
        "tried": len(rules),
        "kept": len(k),
        "top": sum(r.score >= 100 and r.state == "kept" for r in rules.values()),
        "dropped": sum(r.state == "dropped" for r in rules.values()),
        "after_fires": int(f),
        "after_hits": int(h),
        "after_expected": round(float(e), 1),
        "after_score": round(float(s), 2),
    }


# ---- live ------------------------------------------------------------------------------------


def shipped() -> dict:
    return json.loads(PACK.read_text())


def _series(d: dict) -> list[Series]:
    a = np.array([[np.nan if v is None else v for v in row] for row in d["values"]], float)
    return [Series(*k.split(":", 1), a[i]) for i, k in enumerate(d["keys"])]


def pack(ends: list[str], series: list[Series], rules: dict[str, Rule], **more) -> dict:
    v = [[None if not np.isfinite(x) else round(float(x), 3) for x in s.values] for s in series]
    return {"ends": ends, "keys": [s.key for s in series], "values": v, "rules": [asdict(r) for r in rules.values()], **more}


def load() -> dict:
    try:
        d = json.loads(STATE.read_text())
        if d["ends"][-1] >= shipped()["ends"][-1]:
            return d
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return shipped()


def merge(d: dict, ends: list[str], new: list[Series]) -> tuple[list[str], list[Series]]:
    """Add new weeks, and fill in late arrivals; a value once known is never rewritten."""
    old, fresh = _series(d), {s.key: s.values for s in new}
    all_ends = sorted(set(d["ends"]) | {e for e in ends if e > d["ends"][-1]})
    at, src = {e: i for i, e in enumerate(all_ends)}, {e: i for i, e in enumerate(ends)}
    out = []
    for s in old:
        v = np.full(len(all_ends), np.nan)
        v[: len(s.values)] = s.values
        f = fresh.get(s.key)
        if f is not None:
            for e, i in src.items():
                if e in at and not np.isfinite(v[at[e]]):
                    v[at[e]] = f[i]
        out.append(Series(s.sense, s.place, v))
    return all_ends, out


def update() -> dict:
    """Once a week is complete: settle every bet, drop losers, write new rules, and say what is likely next week."""
    from . import ripple
    from . import tripwire as T

    d = load()
    try:
        straits = ripple.fetch()
    except Exception:  # noqa: BLE001 - ships may stay old for a week
        straits = None
    ends, series = merge(d, *weekly(T._state()["history"], straits))
    rules = {r.key: r for r in (Rule(**x) for x in d["rules"])}
    done = len(d["ends"])
    if len(ends) > done:
        w = World(series)
        born = {k for k in rules}
        # Keep the shipped rhythm of a birth every quarter, however often this is called.
        log: list = []
        for t in range(done, len(ends)):
            for e, f in forecast(w, rules, t).items():
                if np.isfinite(w.y[t, w.at[e]]):
                    log.append([ends[t], e, round(f["plain"], 4), round(f["chance"], 4), int(w.y[t, w.at[e]])])
            for r in rules.values():
                if r.state != "dropped":
                    bet(w, r, t)
            if (t - BURN) % EVERY == 0:
                for r in births(w, t, rules):
                    rules[r.key] = r
        d = pack(ends, series, rules, report=d["report"], live=d.get("live", []) + log, live_from=d.get("live_from", ends[done]))
        d["new"] = [k for k in rules if k not in born]
        STATE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, separators=(",", ":")))
        tmp.replace(STATE)
    return d


def _place(key: str) -> tuple[str, str]:
    sense, place = key.split(":", 1)
    return SENSE_NAMES[sense], HOTSPOTS[place].name if place in HOTSPOTS else place


def in_words(r: Rule) -> str:
    (a, x), (b, y) = _place(r.cause), _place(r.effect)
    when = "the week after" if r.lag == 1 else "two weeks later"
    return f"After {'a top-tenth' if r.strict else 'an unusual'} week of {a} ({x}), {b} ({y}) {when} is {'more' if r.sign > 0 else 'less'} likely than its own habits say"


def board(d: dict | None = None) -> dict:
    """The rules that survived, what they say about next week, and how the loop itself is doing."""
    d = d or load()
    rules = {r.key: r for r in (Rule(**x) for x in d["rules"])}
    w, t = World(_series(d)), len(d["ends"])
    nxt = [
        {
            "effect": e,
            "what": " in ".join(_place(e)) if not e.startswith("ships") else ": ".join(_place(e)),
            "plain": round(f["plain"], 3),
            "chance": round(f["chance"], 3),
            "because": [in_words(r) for r in f["rules"]],
            "rules": [r.key for r in f["rules"]],
        }
        for e, f in forecast(w, rules, t).items()
    ]
    kept = sorted((r for r in rules.values() if r.state == "kept"), key=lambda r: -r.score)
    senses: dict[str, list[int]] = {}
    for r in rules.values():
        c = senses.setdefault(r.cause.split(":")[0], [0, 0])
        c[0] += 1
        c[1] += r.kept_at is not None
    trial = sum(r.state == "on trial" for r in rules.values())
    return {
        "week": d["ends"][-1], "tally": tally(rules) | {"on_trial": trial}, "report": d["report"], "live": gain([(0, *x[1:]) for x in d.get("live", [])]) | {"from": d.get("live_from")},
        "senses": sorted(({"sense": SENSE_NAMES[k], "tried": a, "kept": b} for k, (a, b) in senses.items()), key=lambda x: -x["kept"] / x["tried"]),
        "next_week": sorted(nxt, key=lambda x: -abs(x["chance"] - x["plain"])),
        "rules": [{"key": r.key, "text": in_words(r), "score": round(r.score, 1), "born": d["ends"][min(r.born, t - 1)], "fired": r.fires, "came_true": r.hits, "usual_would_be": round(r.expected, 1), "after": r.after} for r in kept],
        "note": "Leads, not findings: shuffled history keeps about half as many rules. They don't touch Oracle's other forecasts until the live score proves them.",
    }  # fmt: skip


def to_seal(d: dict) -> list[tuple[str, str, str, float, dict]]:
    """Every rule at birth and every forecast before its week, for the black box."""
    import calendar

    at = float(calendar.timegm(date.fromisoformat(d["ends"][-1]).timetuple()) + 86400)
    b = board(d)
    out = [
        (f"rule:{k}", "crucible.rule", "crucible", at, {"rule": k, "text": in_words(r)})
        for x in d["rules"]
        if (r := Rule(**x)).key in set(d.get("new", [])) and (k := r.key)
    ]
    return out + [
        (
            f"crucible:{f['effect']}:{b['week']}",
            "crucible.forecast",
            "crucible",
            at,
            {k: f[k] for k in ("effect", "what", "plain", "chance", "rules")} | {"after_week": b["week"]},
        )
        for f in b["next_week"]
    ]
