"""Blind test of the satellite verdict: real events against ordinary days at the same places.

    python scripts/validate_looks.py events   heldout   # real disasters, strikes and fires
    python scripts/validate_looks.py ordinary heldout   # same places, one year earlier

The rules in ``oracle.live.verify`` were tuned on TUNED only. Give a number of days instead
of ``ordinary`` to test another offset.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from oracle.geo import AOI
from oracle.imagery import NoData
from oracle.live.verify import verify

# name, kind, lat, lon, event (UTC), radius km
TUNED = [
    ("Beirut port", "conflict", 33.9015, 35.5185, "2020-08-04T16", 3),
    ("Toropets depot", "conflict", 56.4915, 31.7060, "2024-09-18T03", 4),
    ("Lahaina", "fire", 20.880, -156.680, "2023-08-09T00", 5),
    ("Derna", "flood", 32.765, 22.637, "2023-09-11T02", 5),
    ("Kherson dam", "flood", 46.620, 32.560, "2023-06-06T03", 6),
    ("Tikhoretsk depot", "conflict", 45.890, 40.080, "2024-09-21T03", 5),
    ("Paradise", "fire", 39.760, -121.610, "2018-11-08T15", 6),
    ("Sindh flood", "flood", 27.20, 67.90, "2022-08-25T00", 6),
    ("Moss Landing", "fire", 36.8045, -121.785, "2025-01-17T00", 3),
    ("Pacific Palisades", "fire", 34.055, -118.540, "2025-01-08T00", 5),
    ("Valencia", "flood", 39.36, -0.40, "2024-10-30T00", 6),
    ("Porto Alegre", "flood", -29.98, -51.20, "2024-05-04T00", 6),
    ("Attica fire", "fire", 38.07, 23.86, "2024-08-12T00", 5),
    ("Novaky", "conflict", 48.705, 18.545, "2024-09-02T00", 3),
]
HELDOUT = [
    ("Evia", "fire", 38.93, 23.25, "2021-08-05T00", 6),
    ("Rhodes", "fire", 36.12, 27.98, "2023-07-22T00", 6),
    ("Jasper", "fire", 52.872, -118.08, "2024-07-25T00", 5),
    ("Emilia-Romagna", "flood", 44.50, 12.05, "2023-05-17T00", 7),
    ("Bata explosions", "conflict", 1.795, 9.790, "2021-03-07T14", 3),
    ("Proletarsk oil depot", "conflict", 46.695, 41.70, "2024-08-18T03", 4),
    ("Brumadinho dam", "disaster", -20.135, -44.125, "2019-01-25T15", 4),
    ("Blatten glacier", "disaster", 46.42, 7.82, "2025-05-28T14", 3),
    ("Engels oil depot", "conflict", 51.475, 46.21, "2025-01-08T03", 4),
    ("Alexandroupoli", "fire", 40.98, 26.05, "2023-08-21T00", 7),
    ("Boulder Marshall", "fire", 39.955, -105.16, "2021-12-30T18", 5),
    ("Zambia/Beira flood", "flood", -19.75, 34.30, "2019-03-15T00", 7),
    ("Karachev depot", "conflict", 53.13, 35.03, "2024-10-09T02", 4),
    ("Bandar Abbas port", "conflict", 27.10, 56.06, "2025-04-26T09", 3),
]


def judge(event: tuple, days_before: int) -> list[str]:
    name, layer, lat, lon, t, radius = event
    when = datetime.fromisoformat(t + ":00").replace(tzinfo=timezone.utc) - timedelta(days=days_before)
    out = []
    for source in ["sentinel-2", *(["sentinel-1"] if layer == "flood" else [])]:
        try:
            v = verify(AOI.from_point(lat, lon, radius), layer, when, when + timedelta(days=16), source)
        except NoData as exc:
            out.append(f"{name:22} {source:11} no verdict  {exc}")
            continue
        state = "confirmed" if any(f.persists for f in v.seen) else "likely" if v.seen else "nothing"
        detail = "  ".join(f"{f.kind} {f.area_ha} ha vs controls {f.controls_ha}{f' seasonal {f.seasonal_ha}' if f.seasonal_ha else ''}" for f in v.findings)
        out.append(f"{name:22} {source:11} {state:11} {v.after.date}  {detail}")
    return out


if __name__ == "__main__":
    what, which = (sys.argv[1:] + ["events", "heldout"])[:2] if len(sys.argv) < 3 else sys.argv[1:3]
    days = int(what) if what.isdigit() else {"events": 0, "ordinary": 365}[what]
    with ThreadPoolExecutor(4) as pool:
        for lines in pool.map(lambda e: judge(e, days), HELDOUT if which == "heldout" else TUNED):
            print("\n".join(lines), flush=True)
