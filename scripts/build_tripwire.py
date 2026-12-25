"""Rebuild the tripwire: collect five years of history, replay it, score it, package it.

    python scripts/build_tripwire.py [end date]

Raw days are kept in the cache folder, so a second run is quick. The first downloads several
GB of GDELT day files and takes about ten minutes.
"""

import json
import sys
from datetime import date, timedelta

import numpy as np

from oracle.live import history as H
from oracle.live import tripwire as T

START, TEST_FROM = date(2022, 1, 1), "2023-07-01"
FAMOUS = [("israel", "2023-10-07", "Hamas attack on Israel"), ("caucasus", "2023-09-19", "Azerbaijan takes Karabakh"), ("lebanon", "2024-09-23", "Israel's air campaign in Lebanon"),
          ("syria", "2024-11-27", "Offensive that toppled Assad"), ("congo", "2025-01-26", "M23 takes Goma"), ("kashmir", "2025-05-07", "India-Pakistan strikes"),
          ("iran", "2025-06-13", "Israel-Iran war"), ("syria", "2025-03-06", "Syrian coast massacres"), ("syria", "2025-07-13", "Sweida clashes"),
          ("pakistan", "2025-10-11", "Pakistan-Afghanistan border fighting"), ("sudan", "2025-10-26", "Fall of El Fasher"), ("venezuela", "2026-01-03", "US strikes on Venezuela")]  # fmt: skip


def boot(d: np.ndarray, ok: np.ndarray, base: float) -> list[float]:
    """95% interval of a mean gain, resampling whole eight-week blocks per hotspot."""
    rng = np.random.default_rng(0)
    i, j = np.where(ok)
    u, inv = np.unique((i // 56) * 100 + j, return_inverse=True)
    s, n = np.bincount(inv, d[ok]), np.bincount(inv)
    v = [s[k].sum() / n[k].sum() / base for k in (rng.integers(0, len(u), len(u)) for _ in range(1000))]
    return [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]


def main() -> None:
    end = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today() - timedelta(2)
    d = H.collect(START, end)
    days = T.span(START, end)
    out = {k: {} for k in T.KEYS}
    for k, h in H.HOTSPOTS.items():
        for i in h.iso:
            for day, v in d["net"].get(i, {}).items():
                out[k][day] = max(v, out[k].get(day, 0))
    p = T.Panel.build(days, d["news"], d["jam"], out, d["ships"], d["dead"])
    last = max(day for v in d["dead"].values() for day in v)
    stop = days.index(last) - T.HORIZON + 1  # after this the outcome isn't known yet
    toll = p.toll()
    toll[stop:] = np.nan
    t0 = days.index(TEST_FROM)
    x = p.features()
    rep: dict = {"tested": [TEST_FROM, days[stop - 1]], "hotspots": len(T.KEYS), "toll": {}}
    models = {}
    for thr in T.TOLLS:
        y = np.where(np.isfinite(toll), (toll >= thr).astype(float), np.nan)
        ok = np.isfinite(y)
        ok[:t0] = False
        a, b = T.replay(p, y, TEST_FROM, T.TOLL_USE), T.replay(p, y, TEST_FROM, [k for k in T.TOLL_USE if T.FEATURES[k] == "deaths"])
        ba, bb = (a - y)[ok] ** 2, (b - y)[ok] ** 2
        base = y[ok].mean()
        edges = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.001]
        cal = []
        for lo, hi in zip(edges, edges[1:], strict=False):
            m = ok & (np.nan_to_num(a, nan=-1) >= lo) & (np.nan_to_num(a, nan=-1) < hi)
            if m.sum() > 100:
                cal.append({"said": round(float(a[m].mean()), 2), "happened": round(float(y[m].mean()), 2), "n": int(m.sum())})
        rep["toll"][thr] = {"auc": round(T.auc(a[ok], y[ok]), 3), "brier": round(float(ba.mean()), 4), "brier_base_rate": round(float(base * (1 - base)), 4),
                            "happens": round(float(base), 3), "news_gain": round(float(1 - ba.mean() / bb.mean()), 3), "news_gain_95": boot(np.nan_to_num((b - y) ** 2 - (a - y) ** 2), ok, bb.mean()), "calibration": cal}  # fmt: skip
        fit_on = np.isfinite(y)
        fit_on[:180] = False
        models[thr] = T.asdict(T.fit(x[fit_on], y[fit_on], 30.0 * T.HORIZON, T.TOLL_USE))
    # The alarm for sudden escalations, scored on every onset, then on the famous ones.
    y = p.target()
    y[stop:] = np.nan
    j = T.replay(p, y, TEST_FROM, T.ALARM_USE)
    c = np.cumsum(p.dead, 0)
    usual = np.full(toll.shape, np.inf)
    usual[90:] = (c[90:] - c[:-90]) / 90 * T.HORIZON
    ranks = []
    for i in range(len(T.KEYS)):
        t = t0
        while t < stop:
            if toll[t, i] >= max(200, 4 * usual[t, i]):
                s = t + int(np.argmax(p.dead[t + 1 : t + 15, i] >= max(0.15 * toll[t, i], 5)))
                ranks.append(int(1 + (j[s] > j[s, i]).sum()))
                t = s + 61
            else:
                t += 1
    from scipy.stats import binom

    k, n, luck = sum(r <= 3 for r in ranks), len(ranks), 3 / len(T.KEYS)
    rep["alarm"] = {"onsets": n, "top3_day_before": k, "share": round(k / n, 2), "luck": round(luck, 2), "p_value": round(float(binom.sf(k - 1, n, luck)), 3)}
    rep["famous"] = []
    for key, day, what in FAMOUS:
        t, i = days.index(day) - 1, T.KEYS.index(key)
        rep["famous"].append({"what": what, "day": day, "rank_day_before": int(1 + (j[t] > j[t, i]).sum()), "killed_14d": round(float(np.nan_to_num(toll[t, i])))})
    hist = T.trim({"days": days, "news": d["news"], "jam": d["jam"], "out": out, "ships": d["ships"], "dead": d["dead"], "dead_until": last})
    T.PACK.parent.mkdir(exist_ok=True)
    T.PACK.write_text(json.dumps({"built": end.isoformat(), "models": models, "report": rep, "history": hist}, separators=(",", ":")))
    print(json.dumps(rep, indent=1), f"\n{T.PACK}: {T.PACK.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
