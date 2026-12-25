"""Replay the Crucible on 2022 to today, with 25 shuffled histories as control, and write its data file.

python scripts/build_crucible.py [last-day]        about a minute on four cores
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # four processes, one thread each
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from oracle.live import crucible as C  # noqa: E402
from oracle.live import history as H  # noqa: E402
from oracle.live import ripple  # noqa: E402
from oracle.live import tripwire as T  # noqa: E402

START = date(2022, 1, 1)


def collect(end: date) -> tuple[list[str], list[C.Series]]:
    d = H.collect(START, end)
    out: dict = {k: {} for k in T.KEYS}
    for k, h in H.HOTSPOTS.items():
        for i in h.iso:
            for day, v in d["net"].get(i, {}).items():
                out[k][day] = max(v, out[k].get(day, 0))
    last = max(x for v in d["dead"].values() for x in v)
    h = {
        "days": T.span(START, end),
        "news": d["news"],
        "jam": d["jam"],
        "out": out,
        "ships": d["ships"],
        "dead": d["dead"],
        "dead_until": last,
    }
    ends, s = C.weekly(h, ripple.fetch())
    return ends, [x for x in s if np.isfinite(x.values).sum() >= 60]


def one(job: tuple[list[C.Series], int]) -> tuple[dict, dict, dict]:
    log: list = []
    r = C.run(C.World(*job), log=log)
    return C.tally(r), C.gain(log), r


def main() -> None:
    end = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today() - timedelta(2)
    ends, s = collect(end)
    slides = np.linspace(27, len(ends) - 20 - 27, 25).astype(int).tolist()
    with ProcessPoolExecutor(4) as ex:
        real, *null = list(ex.map(one, [(s, k) for k in [0, *slides]]))
    kept, gains = [n[0]["kept"] for n in null], [n[1].get("brier_gain", 0) for n in null]
    rep = {
        "weeks": [ends[C.BURN], ends[-1]], "series": len(s), "real": real[0] | real[1],
        "shuffled": {"runs": len(null), "kept_mean": round(float(np.mean(kept)), 1), "kept_max": max(kept), "top_mean": round(float(np.mean([n[0]["top"] for n in null])), 1),
                     "runs_forecasting_as_well": int(sum(g >= real[1]["brier_gain"] for g in gains)), "runs_keeping_as_many": int(sum(k >= real[0]["kept"] for k in kept))},
    }  # fmt: skip
    C.PACK.write_text(json.dumps(C.pack(ends, s, real[2], report=rep), separators=(",", ":")))
    print(json.dumps(rep, indent=1), f"{C.PACK}: {C.PACK.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
