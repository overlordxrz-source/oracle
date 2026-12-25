"""Score the dark ship hunter against complete AIS from the Danish Maritime Authority.

    python scripts/validate_darkfleet.py aisdk-2025-02-07.csv [area ...]

Daily files: http://aisdata.ais.dk (free). The straits between Denmark, Sweden and Germany have
dense shore receivers, so nearly every ship over 50 m is in the file. For each radar image it asks:
  found      of the ships that broadcast and lay in view, how many did radar find and name correctly?
  if silent  had those same ships switched AIS off, how many would have been called dark?
  dark       what was called dark although everybody here broadcasts (mostly false alarms, some navy)
  ghosts     broadcasts that were called fake
"""

import csv
import json
import math
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

from oracle import darkfleet as D
from oracle.geo import AOI
from oracle.search import search

AREAS = [("Great Belt", 55.4, 11.0, 25), ("Skagen", 57.75, 10.75, 25), ("Bornholm W", 54.9, 14.0, 25), ("Oresund", 55.9, 12.7, 20), ("Kattegat", 56.7, 11.4, 25),
         ("Fehmarn", 54.6, 11.2, 20)]  # fmt: skip


def load(path: str) -> list[dict]:
    rows = []
    num = lambda v: float(v) if v else None  # noqa: E731
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["Type of mobile"] not in ("Class A", "Class B") or not r["Latitude"] or not r["Longitude"]:
                continue
            t = datetime.strptime(r["# Timestamp"], "%d/%m/%Y %H:%M:%S").replace(tzinfo=timezone.utc)
            rows.append({"mmsi": r["MMSI"], "t": t, "lat": float(r["Latitude"]), "lon": float(r["Longitude"]), "sog": num(r["SOG"]), "cog": num(r["COG"]),
                         "length_m": num(r["Length"]), "name": r["Name"], "kind": r["Ship type"]})  # fmt: skip
    return rows


def main() -> None:
    rows, pick = load(sys.argv[1]), sys.argv[2:]
    day = min(r["t"] for r in rows).replace(hour=0, minute=0, second=0)
    for name, lat, lon, rad in AREAS:
        if pick and name not in pick:
            continue
        aoi = AOI.from_point(lat, lon, rad, name)
        w, s, e, n = aoi.bbox
        for sc in search(aoi, day, day + timedelta(days=1), sources=["sentinel-1"], limit=20, sort="date", min_coverage=0.6).scenes:
            near = [r for r in rows if w - 0.2 < r["lon"] < e + 0.2 and s - 0.1 < r["lat"] < n + 0.1 and abs((r["t"] - sc.datetime).total_seconds()) < 900]
            h = D.hunt(aoi, sc, near, "Danish Maritime Authority")
            named = [x for x in h.of("broadcasting") if (x.ship.length_m or 0) >= 50]
            D.second_look(sc, aoi, named)
            silent = [x for x in named if x.seen_before < 2 and (x.cross_db or 0) >= D.MIN_CROSS_DB and x.length_m >= D.MIN_DARK_M]
            _, sea, where = D._coverage(sc, aoi)
            ships = D.at_moment(near, sc.datetime, sc.extra.get("orbit_state") == "ascending")
            view = [x for x in ships if (x.length_m or 0) >= 50 and D._at(sea, where(x.lon_sar, x.lat_sar))]
            got = {x.ship.mmsi for x in h.of("broadcasting")}
            moving = [x for x in named if (x.ship.sog or 0) > 8]
            raw = [math.dist(*D._xy([x.lat, x.ship.lat], [x.lon, x.ship.lon], lat)) for x in moving]
            print(json.dumps({
                "area": name, "time": f"{sc.datetime:%Y-%m-%d %H:%M}", "in_view": len(view), "found": sum(x.mmsi in got for x in view), "named": len(named),
                "if_silent": len(silent), "dark": len(h.dark), "ghosts": len(h.ghosts),
                "offset_m": [round(x.offset_m) for x in moving], "offset_uncorrected_m": [round(v) for v in raw],
            }), flush=True)  # fmt: skip


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
