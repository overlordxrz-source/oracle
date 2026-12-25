"""Tripwire: how deadly will the next two weeks be, and which places are leaving their normal?

For 29 hotspots, every day, from free sources only:

  words     threats, posturing, breaking of relations, and fighting in the world's news (GDELT)
  jamming   aircraft losing GPS accuracy (gpsjam.org, from ADS-B Exchange)
  outages   internet blackouts (IODA, Georgia Tech)
  straits   ships through the nearby chokepoint (IMF PortWatch), published about five days late
  deaths    organised violence (UCDP), published weeks late, so used with a 50-day delay

Two outputs, judged by replaying July 2023 to late 2026 with models that only ever saw the past:

  toll      P(at least 25 / 100 / 400 killed in the next 14 days). This works: it is well
            calibrated, and news makes it better than the lagging death counts alone.
  unusual   which senses are off this place's own normal. As an alarm for sudden escalations it
            is barely better than luck, and Oracle says so next to it. Jamming, outages and
            ships didn't improve the toll forecast either, so they only appear here.

``scripts/build_tripwire.py`` rebuilds the model and its score sheet from raw data.
"""

from __future__ import annotations

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ..config import CACHE_DIR
from ..http import log
from .history import GROUPS, HOTSPOTS

PACK = Path(__file__).resolve().parent.parent / "data" / "tripwire.json"
HORIZON = 14
MIN_DEATHS, JUMP = 25, 2.5
DEATH_LAG, STRAIT_LAG = 50, 5
KEYS = list(HOTSPOTS)
# feature name -> which sense it belongs to
FEATURES = {
    "fight_now": "words", "fight_trend": "words", "threat_now": "words", "threat_trend": "words", "posture_now": "words", "cold_now": "words",
    "talk_level": "words", "jam_now": "jamming", "jam_level": "jamming", "jam_known": "jamming", "outage": "outages", "strait_drop": "straits",
    "deaths_level": "deaths", "deaths_trend": "deaths", "alarms": "together",
    "fight_abs": "words", "fight_vs_year": "words", "deaths_year": "deaths",
}  # fmt: skip
SENSES = ("words", "jamming", "outages", "straits", "deaths")


def _roll(a: np.ndarray, n: int, lag: int = 0) -> np.ndarray:
    """Mean of the last n days ending ``lag`` days ago, along axis 0, ignoring gaps."""
    ok = np.isfinite(a)
    c = np.cumsum(np.pad(np.where(ok, a, 0.0), [(1, 0)] + [(0, 0)] * (a.ndim - 1)), 0)
    k = np.cumsum(np.pad(ok.astype(float), [(1, 0)] + [(0, 0)] * (a.ndim - 1)), 0)
    i = np.arange(len(a)) + 1 - lag
    hi, lo = np.clip(i, 0, len(a)), np.clip(i - n, 0, len(a))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(k[hi] - k[lo] > 0, (c[hi] - c[lo]) / (k[hi] - k[lo]), np.nan)


def _std(a: np.ndarray, n: int, lag: int = 0) -> np.ndarray:
    return np.sqrt(np.maximum(_roll(a * a, n, lag) - _roll(a, n, lag) ** 2, 0))


@dataclass
class Panel:
    """Everything known per day and hotspot, as arrays (day, hotspot)."""

    days: list[str]
    words: np.ndarray  # (day, hotspot, family), share of world events in 1/100,000
    jam: np.ndarray  # share of aircraft that lost accuracy
    out: np.ndarray  # hours of internet outage
    strait: np.ndarray  # ships a day
    dead: np.ndarray

    @classmethod
    def build(cls, days: list[str], news: dict, jam: dict, out: dict, ships: dict, dead: dict) -> Panel:
        n, m = len(days), len(KEYS)
        w = np.full((n, m, len(GROUPS)), np.nan)
        j, s = np.full((n, m), np.nan), np.full((n, m), np.nan)
        o, d = np.zeros((n, m)), np.zeros((n, m))
        for i, day in enumerate(days):
            nd, jd = news.get(day), jam.get(day)
            for k, key in enumerate(KEYS):
                if nd and key in nd and nd["world"][4] > 5000:
                    w[i, k] = np.array(nd[key]) / nd["world"][4] * 1e5
                if jd and key in jd and jd[key][1] >= 20:
                    j[i, k] = jd[key][0] / jd[key][1]
                o[i, k] = (out.get(key) or {}).get(day, 0.0)
                d[i, k] = (dead.get(key) or {}).get(day, 0.0)
                v = [ships[x][day] for x in HOTSPOTS[key].straits if day in ships.get(x, {})]
                if v:
                    s[i, k] = sum(v)
        return cls(days, w, j, o, s, d)

    def features(self) -> np.ndarray:
        """(day, hotspot, feature); row t uses only what was public at the end of day t."""
        lw = np.log1p(self.words)
        g = {name: lw[..., i] for i, name in enumerate(GROUPS)}

        def z(a: np.ndarray, n: int = 3, base: int = 60, floor: float = 0.15) -> np.ndarray:
            return np.clip((_roll(a, n) - _roll(a, base, n)) / np.maximum(_std(a, base, n) / math.sqrt(n) * 1.7, floor), -4, 8)

        jam = np.sqrt(np.clip(self.jam, 0, 1))
        lag = STRAIT_LAG
        with np.errstate(invalid="ignore", divide="ignore"):
            drop = 1 - _roll(self.strait, 7, lag) / _roll(self.strait, 90, lag + 7)
        f = {
            "fight_now": z(g["fight"]),
            "fight_trend": _roll(g["fight"], 7) - _roll(g["fight"], 28, 7),
            "threat_now": z(g["threat"]),
            "threat_trend": _roll(g["threat"], 7) - _roll(g["threat"], 28, 7),
            "posture_now": z(g["posture"]),
            "cold_now": z(g["cold"]),
            "talk_level": _roll(g["fight"], 28) - _roll(g["fight"], 180, 28),
            "jam_now": z(jam, 3, 60, 0.02),
            "jam_level": _roll(jam, 14) * 5,
            "jam_known": np.isfinite(_roll(jam, 14)).astype(float),
            "outage": np.log1p(_roll(self.out, 7) * 7),
            "strait_drop": np.clip(drop * 5, -2, 5),
            "deaths_level": np.log1p(_roll(self.dead, 90, DEATH_LAG) * 14),
            "deaths_trend": np.log1p(_roll(self.dead, 28, DEATH_LAG) * 14) - np.log1p(_roll(self.dead, 180, DEATH_LAG) * 14),
        }
        f["fight_abs"] = _roll(g["fight"], 14)
        f["fight_vs_year"] = _roll(g["fight"], 14) - _roll(g["fight"], 90, DEATH_LAG)  # since the last deaths we know of
        f["deaths_year"] = np.log1p(_roll(self.dead, 365, DEATH_LAG) * 14)
        f["alarms"] = sum((np.nan_to_num(f[k]) > 2).astype(float) for k in ("fight_now", "threat_now", "posture_now", "jam_now")) + (
            np.nan_to_num(f["outage"]) > 1.5
        )
        return np.nan_to_num(np.stack([f[k] for k in FEATURES], -1))

    def toll(self) -> np.ndarray:
        """People killed in the next 14 days; NaN where the future isn't known."""
        c = np.cumsum(np.vstack([np.zeros(self.dead.shape[1]), self.dead]), 0)
        out = np.full(self.dead.shape, np.nan)
        out[: -HORIZON - 1] = (c[1 + HORIZON :] - c[: -HORIZON - 1])[1:]
        return out

    def target(self) -> np.ndarray:
        """1 when the next 14 days bring an escalation; NaN where the future isn't known."""
        d = self.dead
        c = np.cumsum(np.vstack([np.zeros(d.shape[1]), d]), 0)
        n = len(d)
        y = np.full(d.shape, np.nan)
        for t in range(90, n - HORIZON):
            nxt = c[t + 1 + HORIZON] - c[t + 1]
            usual = (c[t + 1] - c[t + 1 - 90]) / 90 * HORIZON
            y[t] = nxt >= np.maximum(MIN_DEATHS, JUMP * usual)
        return y


# --------------------------------------------------------------------------- the model


@dataclass
class Model:
    mean: list[float]
    scale: list[float]
    coef: list[float]
    bias: float
    use: list[str]

    def logit(self, x: np.ndarray) -> np.ndarray:
        i = [list(FEATURES).index(k) for k in self.use]
        return ((x[..., i] - self.mean) / self.scale) @ np.array(self.coef) + self.bias

    def p(self, x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-self.logit(x)))

    def why(self, x: np.ndarray) -> dict[str, float]:
        """How much each sense pushes the odds, in log-odds against an average day."""
        out = dict.fromkeys((*SENSES, "together"), 0.0)
        for k, m, s, c in zip(self.use, self.mean, self.scale, self.coef, strict=True):
            out[FEATURES[k]] += float((x[list(FEATURES).index(k)] - m) / s * c)
        return out


def fit(x: np.ndarray, y: np.ndarray, l2: float = 30.0, use: list[str] | None = None) -> Model:
    """Ridge logistic regression by Newton's method."""
    use = use or list(FEATURES)
    i = [list(FEATURES).index(k) for k in use]
    x = x[:, i]
    m, s = x.mean(0), np.maximum(x.std(0), 1e-3)
    a = np.column_stack([(x - m) / s, np.ones(len(x))])
    w = np.zeros(a.shape[1])
    w[-1] = math.log(max(y.mean(), 1e-3) / max(1 - y.mean(), 1e-3))
    reg = np.append(np.full(len(i), l2), 0.0)
    for _ in range(30):
        p = 1 / (1 + np.exp(-(a @ w)))
        step = np.linalg.solve((a.T * (p * (1 - p))) @ a + np.diag(reg + 1e-9), a.T @ (y - p) - reg * w)
        w += step
        if np.abs(step).max() < 1e-6:
            break
    return Model(m.tolist(), s.tolist(), w[:-1].tolist(), float(w[-1]), use)


def auc(p: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata

    n1 = y.sum()
    n0 = len(y) - n1
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def replay(panel: Panel, y: np.ndarray, start: str = "2023-07-01", use: list[str] | None = None, l2: float = 30.0, wait: int = 60) -> np.ndarray:
    """P for every day and hotspot, each made by a model that only knew the past.

    Retrained every quarter, on days whose outcome had been published by then (``wait`` days).
    """
    x = panel.features()
    n = len(panel.days)
    out = np.full(y.shape, np.nan)
    t0 = panel.days.index(start)
    for a in range(t0, n, 91):
        past = slice(180, max(a - HORIZON - wait, 181))
        xx, yy = x[past].reshape(-1, x.shape[-1]), y[past].reshape(-1)
        ok = np.isfinite(yy)
        # 14-day windows overlap, so 14 neighbouring days are about one fact: weigh them that way.
        out[a : a + 91] = fit(xx[ok], yy[ok], l2 * HORIZON, use).p(x[a : a + 91])
    return out


def span(start: date, end: date) -> list[str]:
    return [(start + timedelta(i)).isoformat() for i in range((end - start).days + 1)]


# --------------------------------------------------------------------------- today

TOLLS = (25, 100, 400)
ALARM_USE = [k for k in FEATURES if k not in ("fight_abs", "fight_vs_year", "deaths_year")]
TOLL_USE = [k for k, v in FEATURES.items() if v in ("words", "deaths")]
KEEP_DAYS = 560  # a year of deaths plus their delay, plus room for the chart
STATE = CACHE_DIR / "tripwire_state.json"
_lock = threading.Lock()


def shipped() -> dict:
    """The packaged model, its score sheet and recent history."""
    return json.loads(PACK.read_text())


def _state() -> dict:
    base = shipped()
    try:
        mine = json.loads(STATE.read_text())
        if mine["days"][-1] >= base["history"]["days"][-1]:
            base["history"] = mine
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return base


def refresh(workers: int = 4, max_days: int = 120) -> dict:
    """Bring the history up to yesterday. Only missing days are fetched; a failed source just stays old."""
    from . import history as H

    with _lock:
        h = _state()["history"]
        end = datetime.now(timezone.utc).date() - timedelta(1)
        first = max(date.fromisoformat(h["days"][-1]) - timedelta(3), end - timedelta(max_days))
        need = [d for d in span(first, end) if d not in h["news"] or d not in h["jam"]]
        with H._client(90) as c, ThreadPoolExecutor(workers) as pool:

            def quiet(fn, *a):
                try:
                    return fn(*a)
                except Exception as exc:  # noqa: BLE001 - one dead source must not stop the rest
                    log(f"  tripwire: {fn.__name__} {a[0]}: {type(exc).__name__}")
                    return None

            news = {d: pool.submit(quiet, H.news_day, d, c) for d in need if d not in h["news"]}
            jam = {d: pool.submit(quiet, H.jam_day, d, c) for d in need if d not in h["jam"]}
            isos = sorted({i for x in HOTSPOTS.values() for i in x.iso})
            nets = {i: pool.submit(quiet, H.outages, i, first, end, c) for i in isos}
            ships = pool.submit(quiet, H.ships, end - timedelta(40), end)
            dead = pool.submit(quiet, H.recent_deaths)
            for k, fs in (("news", news), ("jam", jam)):
                h[k].update({d: f.result() for d, f in fs.items() if f.result()})
            for key, x in HOTSPOTS.items():
                for i in x.iso:
                    for d, v in (nets[i].result() or {}).items():
                        h["out"].setdefault(key, {})[d] = max(v, h["out"].get(key, {}).get(d, 0))
            for name, v in (ships.result() or {}).items():
                h["ships"].setdefault(name, {}).update(v)
            for month, v in (dead.result() or {}).items():  # a newer release replaces the whole month
                for key in KEYS:
                    old = {d: n for d, n in h["dead"].get(key, {}).items() if d[:7] != month}
                    h["dead"][key] = old | v.get(key, {})
                h["dead_until"] = max(h["dead_until"], max((d for x in v.values() for d in x), default=""))
        h["days"] = span(date.fromisoformat(h["days"][0]), end)
        h = trim(h)
        STATE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(h, separators=(",", ":")))
        tmp.replace(STATE)
        return h


def trim(h: dict, keep: int = KEEP_DAYS) -> dict:
    first = h["days"][-keep:][0]
    cut = lambda d: {k: v for k, v in d.items() if k >= first}  # noqa: E731
    return {
        "days": h["days"][-keep:], "news": cut(h["news"]), "jam": cut(h["jam"]), "dead_until": h["dead_until"],
        **{k: {a: cut(b) for a, b in h[k].items()} for k in ("out", "ships", "dead")},
    }  # fmt: skip


def panel(h: dict) -> Panel:
    return Panel.build(h["days"], h["news"], h["jam"], h["out"], h["ships"], h["dead"])


def _unusual(p: Panel, x: np.ndarray, i: int) -> list[dict]:
    """What is off this place's own normal today, in words."""
    f = dict(zip(FEATURES, x[-1, i], strict=True))
    w = p.words[:, i]
    out = []

    def times(col: int) -> float:
        now, was = _roll(w[:, col], 3)[-1], _roll(w[:, col], 60, 3)[-1]
        return float(now / was) if was and np.isfinite(now / was) else 1.0

    for k, col, what in (("fight_now", 3, "reports of fighting"), ("threat_now", 0, "threats"), ("posture_now", 1, "military posturing"),
                         ("cold_now", 2, "relations breaking down")):  # fmt: skip
        if f[k] >= 2 and times(col) >= 1.3 and _roll(w[:, col], 3)[-1] >= 4:  # a handful of reports is no signal
            out.append({"sense": "words", "z": round(float(f[k]), 1), "text": f"{what} in the news at {times(col):.1f}x normal"})
    if f["jam_now"] >= 2 and np.isfinite(p.jam[-4:, i]).any():
        out.append({"sense": "jamming", "z": round(float(f["jam_now"]), 1),
                    "text": f"GPS jamming hits {np.nanmean(p.jam[-4:, i]):.0%} of aircraft, up from {np.nanmean(p.jam[-64:-4, i]):.0%}"})  # fmt: skip
    dark = _dark(p)
    # Unrelated countries going dark in the same week is the meter failing, not the world.
    if dark[i] and dark.sum() <= 3:
        k = int((p.out[-7:, i] >= 3).sum())
        out.append({"sense": "outages", "z": 2.0, "text": f"internet outages on {k} day{'s' * (k > 1)} this week"})
    if f["strait_drop"] / 5 >= 0.2:
        out.append({"sense": "straits", "z": round(float(f["strait_drop"]) * 2, 1), "text": f"{f['strait_drop'] / 5:.0%} fewer ships through the strait than usual"})  # fmt: skip
    return sorted(out, key=lambda r: -r["z"])


def _dark(p: Panel) -> np.ndarray:
    """Which hotspots had clearly more internet outage this week than in the two months before."""
    week, before = p.out[-7:].sum(0), p.out[-67:-7].sum(0) / 60 * 7
    return ((p.out[-7:] >= 3).sum(0) >= 1) & (week >= 6) & (week > 3 * before)


def assess(days_back: int = 120) -> dict:
    """Every hotspot today: chance of 25 / 100 / 400 deaths in two weeks, and what is off normal."""
    s = _state()
    h = s["history"]
    p = panel(h)
    x = p.features()
    m = {int(k): Model(**v) for k, v in s["models"].items()}
    prob = np.stack([m[t].p(x) for t in TOLLS], -1)
    prob = np.minimum.accumulate(prob, -1)  # 400 can't be likelier than 100
    # What the delayed counts alone say: the last full fortnight we know of.
    n = len(p.days)
    known = _roll(p.dead, 28, DEATH_LAG) * HORIZON
    rows = []
    for i, key in enumerate(KEYS):
        spot = HOTSPOTS[key]
        odd = _unusual(p, x, i)
        w, so, e, no = spot.bbox
        week = prob[max(n - 8, 0), i, 1]
        rows.append({
            "key": key, "name": spot.name, "bbox": spot.bbox, "lat": round((so + no) / 2, 2), "lon": round((w + e) / 2, 2),
            "p25": round(float(prob[-1, i, 0]), 3), "p100": round(float(prob[-1, i, 1]), 3), "p400": round(float(prob[-1, i, 2]), 3),
            "p100_week_ago": round(float(week), 3), "last_known": round(float(known[-1, i])),
            "unusual": odd, "alarms": len({o["sense"] for o in odd}), "strength": round(sum(o["z"] for o in odd), 1),
            "trend": [round(float(v), 3) for v in prob[-days_back:, i, 1][::2]],
        })  # fmt: skip
    rows.sort(key=lambda r: (-r["p100"], -r["p25"]))
    last = max((d for d in h["news"]), default=h["days"][-1])
    return {"until": last, "deaths_until": h["dead_until"], "horizon_days": HORIZON, "hotspots": rows, "report": s["report"]}


def sentence(r: dict) -> str:
    """One hotspot in plain words."""
    t = f"{r['name']}: {r['p100']:.0%} chance that 100 or more people are killed in the next 14 days (25 or more: {r['p25']:.0%}, 400 or more: {r['p400']:.0%})"
    d = r["p100"] - r["p100_week_ago"]
    if abs(d) >= 0.05:
        t += f", {'up' if d > 0 else 'down'} from {r['p100_week_ago']:.0%} a week ago"
    if r["unusual"]:
        t += ". Off its normal: " + "; ".join(o["text"] for o in r["unusual"][:3])
    return t + "."


def to_seal(a: dict) -> list[tuple[str, str, str, float, dict]]:
    """Today's forecasts for the black box: one entry per place and day, made before the outcome."""
    t = datetime.fromisoformat(a["until"]).replace(tzinfo=timezone.utc).timestamp()
    return [
        (f"tripwire:{r['key']}:{a['until']}", "forecast.tripwire", "tripwire", t,
         {"place": r["name"], "from": a["until"], "days": a["horizon_days"], **{k: round(r[k], 4) for k in ("p25", "p100", "p400")}})
        for r in a["hotspots"]
    ]  # fmt: skip
