"""How often did 'will X strike or invade Y by <date>' markets come true, given their price six days before?

    python scripts/build_flash_track.py

Reads closed questions from Polymarket's public API, takes each price six days before the deadline
written in the question, and saves only counts per price band to oracle/data/flash_track.json.
Questions settled earlier than that are left out: at six days before, they had no price to judge.
"""

import calendar
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import httpx

from oracle.config import USER_AGENT
from oracle.live.flashpoint import TRACK, target

DAYS = 6
GAMMA, DATA = "https://gamma-api.polymarket.com", "https://data-api.polymarket.com/v2"
TAGS = ("geopolitics", "middle-east", "world", "ukraine", "iran", "israel", "venezuela", "china")
BINS = (0, 0.02, 0.05, 0.1, 0.3, 0.6, 0.9, 1.01)
MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
BY = re.compile(r"\b(?:by|before|in)\s+(?:end of\s+)?(" + "|".join(MONTHS) + r")\s*(\d{1,2})?(?:st|nd|rd|th)?(?:,?\s*(20\d\d))?", re.I)
c = httpx.Client(timeout=30, headers={"User-Agent": USER_AGENT})


def get(url: str, **params):
    for k in range(4):
        try:
            r = c.get(url, params=params)
            if r.status_code == 200:
                return r.json()
        except httpx.HTTPError:
            pass
        time.sleep(1 + k)
    return []


def deadline(q: str, closed: datetime) -> datetime | None:
    m = BY.search(q)
    if not m:
        return None
    mo = MONTHS[m[1].lower()]
    y = int(m[3]) if m[3] else min((closed.year - 1, closed.year, closed.year + 1), key=lambda y: abs((datetime(y, mo, 15, tzinfo=timezone.utc) - closed).days))
    try:
        return datetime(y, mo, int(m[2]) if m[2] else calendar.monthrange(y, mo)[1], 23, 59, tzinfo=timezone.utc)
    except ValueError:
        return None


def judged(m: dict) -> dict | None:
    p = float(json.loads(m["outcomePrices"])[0])
    if 0.01 <= p <= 0.99:
        return None
    done = datetime.fromisoformat(re.sub(r"(Z|\+00(:00)?)$", "", m["closedTime"]).replace(" ", "T")[:19]).replace(tzinfo=timezone.utc)
    end = deadline(m["question"], done)
    if end is None or done.timestamp() < (t := end.timestamp() - DAYS * 86400):
        return None
    d = get(f"{DATA}/prices-history", token_id=json.loads(m["clobTokenIds"])[0], as_of=int(t))
    h = [x for x in (d.get("data") if d else None) or [] if t - 3 * 86400 <= x["timestamp"] <= t]
    return {"p": h[-1]["price"], "y": round(p), "where": target(m["question"]), "month": f"{end:%Y-%m}"} if h else None


def main() -> None:
    with ThreadPoolExecutor(12) as ex:
        pages = ex.map(
            lambda a: get(f"{GAMMA}/events", closed="true", limit=100, offset=a[1], tag_slug=a[0], order="volume", ascending="false"),
            [(t, o) for t in TAGS for o in range(0, 1000, 100)],
        )
        ms = {m["id"]: m for page in pages for e in page for m in e.get("markets") or []}
        ms = [m for m in ms.values() if m.get("closed") and m.get("closedTime") and m.get("outcomes") == '["Yes", "No"]' and float(m.get("volumeNum") or 0) >= 20_000 and target(m["question"])]
        rows = [r for r in ex.map(judged, ms) if r]
    out = []
    for a, b in zip(BINS, BINS[1:], strict=False):
        s = [r for r in rows if a <= r["p"] < b]
        if s:
            yes = [r for r in s if r["y"]]
            out.append({"from": a, "to": b, "asked": len(s), "came_true": len(yes), "mean_price": round(sum(r["p"] for r in s) / len(s), 3),
                        "episodes": len({(r["where"], r["month"]) for r in yes})})  # fmt: skip
            print(out[-1])
    TRACK.write_text(json.dumps({"days_before": DAYS, "until": datetime.now(timezone.utc).date().isoformat(), "asked": len(rows), "bins": out}, indent=1) + "\n")
    print(f"{len(rows)} questions of {len(ms)} -> {TRACK}")


if __name__ == "__main__":
    main()
