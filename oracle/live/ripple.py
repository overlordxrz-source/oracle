"""Ripple: when a strait chokes, where do the ships go?

The IMF's PortWatch counts ships through 28 chokepoints every day from their AIS, since 2019. That
is long enough to hold real shocks: the Ever Given, the Red Sea attacks, the Panama drought. From
it this learns two things: which passages are off their own normal right now, and, for each, which
others have moved with or against it before, by more than chance allows.

A learned link is a habit of the past, not a law, and it does not prove cause.
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime, timedelta, timezone

import httpx
import numpy as np

from ..config import CACHE_DIR, USER_AGENT
from .history import PORTWATCH

# Where to draw them: lat, lon
WHERE = {
    "Bab el-Mandeb Strait": (12.6, 43.3), "Balabac Strait": (7.6, 117.0), "Bering Strait": (65.8, -168.9), "Bohai Strait": (38.4, 121.0),
    "Bosporus Strait": (41.1, 29.1), "Cape of Good Hope": (-35.0, 18.5), "Dover Strait": (51.0, 1.5), "Gibraltar Strait": (35.95, -5.6),
    "Kerch Strait": (45.2, 36.5), "Korea Strait": (34.6, 129.6), "Lombok Strait": (-8.6, 115.8), "Luzon Strait": (20.5, 121.0),
    "Magellan Strait": (-53.5, -70.6), "Makassar Strait": (-1.5, 118.0), "Malacca Strait": (2.6, 101.2), "Mindoro Strait": (12.3, 120.7),
    "Mona Passage": (18.3, -67.8), "Ombai Strait": (-8.5, 125.0), "Oresund Strait": (55.8, 12.7), "Panama Canal": (9.1, -79.7),
    "Strait of Hormuz": (26.5, 56.4), "Suez Canal": (30.5, 32.3), "Sunda Strait": (-5.9, 105.8), "Taiwan Strait": (24.5, 119.5),
    "Torres Strait": (-10.2, 142.2), "Tsugaru Strait": (41.4, 140.5), "Windward Passage": (20.0, -73.8), "Yucatan Channel": (21.8, -85.7),
}  # fmt: skip
KINDS = {"all": "n_total", "tankers": "n_tanker", "containers": "n_container"}
FILE = CACHE_DIR / "ripple.json"
MIN_SHIPS = 5.0  # a day; below that a quiet week is just a quiet week
LAGS = (0, 1, 2, 3)  # weeks


def fetch(max_age_h: float = 24) -> dict:
    """{strait: {kind: [ships per day]}} with the first day, refreshed daily."""
    if FILE.exists() and time.time() - FILE.stat().st_mtime < max_age_h * 3600:
        return json.loads(FILE.read_text())
    rows: list[dict] = []
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60) as c:
        while True:
            q = {"where": "1=1", "outFields": "date,portname," + ",".join(KINDS.values()), "orderByFields": "ObjectId",
                 "resultOffset": len(rows), "resultRecordCount": 1000, "f": "json"}  # fmt: skip
            r = c.get(PORTWATCH, params=q)
            r.raise_for_status()
            d = r.json()
            if "error" in d:
                raise RuntimeError(f"PortWatch: {d['error'].get('message')}")
            got = [f["attributes"] for f in d.get("features", [])]
            rows += got
            if not got or not d.get("exceededTransferLimit"):
                break
    out = tabulate(rows)
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, separators=(",", ":")))
    tmp.replace(FILE)
    return out


def _day(v: object) -> date:
    if isinstance(v, int | float):
        return datetime.fromtimestamp(v / 1000, timezone.utc).date()
    return date.fromisoformat(str(v)[:10])


def tabulate(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("PortWatch returned nothing")
    days = [_day(r["date"]) for r in rows]
    d0, n = min(days), (max(days) - min(days)).days + 1
    s: dict[str, dict[str, list]] = {}
    for d, r in zip(days, rows, strict=True):
        t = s.setdefault(r["portname"], {k: [None] * n for k in KINDS})
        for k, col in KINDS.items():
            t[k][(d - d0).days] = r[col]
    return {"first": d0.isoformat(), "days": n, "straits": s}


def weekly(d: dict, kind: str = "all") -> tuple[list[str], np.ndarray]:
    """(names, ships a day averaged over whole weeks ending on the newest day): (week, strait)."""
    names = sorted(d["straits"])
    a = np.array([d["straits"][k][kind] for k in names], float).T
    a = a[len(a) % 7 :].reshape(-1, 7, len(names))
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(a).sum(1) >= 5
        return names, np.where(ok, np.nansum(a, 1) / np.maximum(np.isfinite(a).sum(1), 1), np.nan)


def normal(w: np.ndarray, t: int, gap: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Usual level before week ``t`` and its ordinary week-to-week wobble (both robust)."""
    past = w[max(t - gap - 52, 0) : max(t - gap, 1)]
    mid = np.nanmedian(past, 0)
    return mid, np.maximum(1.48 * np.nanmedian(np.abs(past - mid), 0), np.sqrt(np.maximum(mid, 0.5) / 7))


def off_normal(names: list[str], w: np.ndarray, t: int | None = None, z: float = 4.0) -> list[dict]:
    """Passages running far from their own past year, worst first. Uses nothing after week ``t``."""
    t = len(w) - 1 if t is None else t
    mid, sd = normal(w, t)
    out = []
    for j, k in enumerate(names):
        if not np.isfinite(w[t, j]) or not mid[j] >= MIN_SHIPS:
            continue
        s = (w[t, j] - mid[j]) / sd[j]
        ch = w[t, j] / mid[j] - 1
        if abs(s) >= z and abs(ch) >= 0.15:
            since = t
            while since > 0 and (w[since - 1, j] - mid[j]) / sd[j] * np.sign(s) >= z / 2:
                since -= 1
            out.append({"strait": k, "now": round(float(w[t, j]), 1), "usual": round(float(mid[j]), 1),
                        "change": round(float(ch), 2), "z": round(float(s), 1), "weeks": t - since + 1})  # fmt: skip
    return sorted(out, key=lambda r: -abs(r["change"]))


def to_seal() -> list[tuple[str, str, str, float, dict]]:
    """The newest week of every strait for the black box, normal ones too: a quiet reading is also knowledge."""
    d = fetch()
    end = (date.fromisoformat(d["first"]) + timedelta(d["days"] - 1)).isoformat()
    at = datetime.fromisoformat(end).replace(tzinfo=timezone.utc).timestamp()
    out = []
    for kind in KINDS:
        names, w = weekly(d, kind)
        t = len(w) - 1
        mid, sd = normal(w, t)
        alarm = {r["strait"] for r in off_normal(names, w, t)}
        for j, k in enumerate(names):
            if np.isfinite(w[t, j]) and mid[j] > 0:
                out.append((f"strait:{kind}:{k}:{end}", "economy.strait", "portwatch", at,
                            {"strait": k, "ships": kind, "week_to": end, "now": round(float(w[t, j]), 1), "usual": round(float(mid[j]), 1),
                             "change": round(float(w[t, j] / mid[j] - 1), 3), "z": round(float((w[t, j] - mid[j]) / sd[j]), 2),
                             "alarm": k in alarm}))  # fmt: skip
    return out


def _moves(w: np.ndarray) -> np.ndarray:
    """Each strait's log change over four weeks, minus the season and what world shipping did."""
    x = np.log(np.maximum(w, 0.5))
    x = np.where(np.isfinite(x), x, np.nanmedian(x, 0))
    m = np.vstack([np.full((4, x.shape[1]), 0.0), x[4:] - x[:-4]])
    m -= np.median(m, 1, keepdims=True)
    return np.clip(m, -1.5, 1.5)


def links(names: list[str], w: np.ndarray, shuffles: int = 400, seed: int = 0) -> list[dict]:
    """Pairs that moved together or apart, beyond what sliding one against the other in time produces.

    The bar is the largest link anywhere in each shuffled world, so testing 700 pairs is paid for.
    """
    big = np.nanmedian(w, 0) >= MIN_SHIPS
    keep = [j for j in range(len(names)) if big[j]]
    m = _moves(w)[:, keep]
    m = (m - m.mean(0)) / np.maximum(m.std(0), 1e-9)
    n = len(m)

    def corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.stack([a[: n - k].T @ b[k:] / (n - k) for k in LAGS])  # row strait leads column by k weeks

    c = corr(m, m)
    rng = np.random.default_rng(seed)
    off = ~np.eye(len(keep), dtype=bool)
    peak = np.empty(shuffles)
    for s in range(shuffles):
        q = np.stack([np.roll(m[:, j], int(rng.integers(12, n - 12))) for j in range(len(keep))], 1)
        peak[s] = np.abs(corr(q, q))[:, off].max()
    out = []
    for a in range(len(keep)):
        for b in range(len(keep)):
            if a == b:
                continue
            k = int(np.abs(c[:, a, b]).argmax())
            r = float(c[k, a, b])
            p = float((np.sum(peak >= abs(r)) + 1) / (shuffles + 1))
            if p < 0.05 and (k > 0 or a < b):
                out.append(
                    {"from": names[keep[a]], "to": names[keep[b]], "lag_weeks": LAGS[k], "r": round(r, 2), "chance": round(p, 4)}
                )
    return sorted(out, key=lambda x: -abs(x["r"]))


def assess(kind: str = "all") -> dict:
    d = fetch()
    names, w = weekly(d, kind)
    now = off_normal(names, w)
    known = links(names, w)
    for r in now:
        r["linked"] = [x for x in known if r["strait"] in (x["from"], x["to"])][:6]
    end = date.fromisoformat(d["first"]) + timedelta(d["days"] - 1)
    return {"until": end.isoformat(), "kind": kind, "off_normal": now, "links": known, "weeks": len(w), "source": "IMF PortWatch",
            "where": {k: v for k, v in WHERE.items() if k in names}}  # fmt: skip
