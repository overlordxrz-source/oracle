"""``oracle world | fleet | berths | sharp``: the live side of Oracle in a terminal."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path


def _ago(t: datetime) -> str:
    h = (datetime.now(timezone.utc) - t).total_seconds() / 3600
    return f"{h * 60:.0f}m" if h < 2 else f"{h:.0f}h" if h < 48 else f"{h / 24:.0f}d"


def cmd_world(a: argparse.Namespace) -> None:
    from ..gazetteer import distance_km, gazetteer
    from .hub import Hub

    print("reading the live feeds (up to a minute) ...", file=sys.stderr)
    h = Hub(cue=False).once(timeout=55)
    sits = h.situations
    if a.where:
        p = gazetteer().find(a.where) or gazetteer().locate(a.where)
        if p is None:
            sys.exit(f"don't know where {a.where!r} is")
        reach = a.radius or max(p.radius_km * 1.3, 300)
        sits = [s for s in sits if distance_km(p.lat, p.lon, s.lat, s.lon) <= reach]
    if a.kind:
        sits = [s for s in sits if s.layer == a.kind]
    for s in sits[: a.limit]:
        print(f"{s.score:.2f}  {s.layer:<9} {s.title[:100]}\n      {s.place}, {_ago(s.last)} ago; {s.why}")
    down = [f.name for f in h.feeds if f.fails]
    print(
        f"\n{len(sits)} situations from {len(h.signals)} reports, {len(h.air)} military aircraft, {len(h.sea)} ships"
        + (f"; feeds down: {', '.join(down)}" if down else "")
    )
    h.stop()


def cmd_fleet(_: argparse.Namespace) -> None:
    from . import fleet

    for s in fleet.current(fleet.reports()):
        print(f"{s['hull']:<8} {s['name']:<28} {s['status']:<9} {s['where']:<34} reported {s['as_of']}")
    print("\nFrom USNI News' weekly tracker: reported regions, not live positions.")


def cmd_berths(a: argparse.Namespace) -> None:
    from ..berths import HARBORS, census, find_harbor
    from ..imagery import NoData

    h = find_harbor(a.harbor) if a.harbor else None
    if h is None:
        print("\n".join(sorted(x.name for x in HARBORS.values())))
        sys.exit(f"\nunknown harbour {a.harbor!r}; pick one from the list" if a.harbor else 0)
    try:
        c = census(h, months=a.months)
    except NoData as exc:
        sys.exit(str(exc))
    k = c.latest
    print(f"{h.name}: {len(c.looks)} clear Sentinel-2 images, newest {k.scene.date}")
    for x in sorted(k.hulls, key=lambda x: -x.length_m):
        print(f"  {x.length_m:4.0f} x {x.width_m:3.0f} m  {x.cls:<28} berth {x.berth}  {x.lat:.5f},{x.lon:.5f}")
    print("berth log (150 m and up)")
    for v in c.timeline():
        if v["length_m"] >= 150:
            print(
                f"  berth {v['berth']:<3} {v['length_m']:4} m  {v['cls']:<28} {v['first_seen']} .. {v['last_seen'] if v['left_before'] else 'still there'}"
            )
    if a.out:
        Path(a.out).write_bytes(c.png(None))
        print(f"wrote {a.out}")


def cmd_sharp(a: argparse.Namespace) -> None:
    from ..geo import parse_aoi
    from ..sources.wayback import versions
    from .cue import image_path
    from .sharp import dossier

    lat, lon = parse_aoi(a.where, 1).center
    d = dossier(lat, lon, detect=not a.no_yolo)
    print(d["text"])
    for s in d["shots"]:
        print(f"  {s['date']}  {s['gsd']:.2f} m  {s['source']:<14} {s['platform']}  (downloadable, {s['license']})")
    for v in versions(round(lat, 4), round(lon, 4)):
        print(
            f"  {v.get('captured') or v['date'] + '*'}  {v.get('resolution') or '?'} m  esri wayback   {v.get('provider') or ''}  (view only)"
        )
    if d["census"] and (p := image_path(d["census"]["id"], "after")):
        print(f"picture with boxes: {p}")


def register(sub) -> None:
    sp = sub.add_parser("world", help="what is happening right now: fused, ranked live situations")
    sp.add_argument("where", nargs="?", help="only around this place, sea or country")
    sp.add_argument("-r", "--radius", type=float, help="km around it")
    sp.add_argument("-k", "--kind", help="conflict, maritime, naval, unrest, disaster, fire, flood, quake, jamming, outage ...")
    sp.add_argument("-n", "--limit", type=int, default=20)
    sp.set_defaults(fn=cmd_world)

    sp = sub.add_parser("fleet", help="where US carriers and amphibious ships were last reported")
    sp.set_defaults(fn=cmd_fleet)

    sp = sub.add_parser("berths", help="measure every hull in a naval harbour over time (Sentinel-2)")
    sp.add_argument("harbor", nargs="?", help="e.g. Yokosuka, Norfolk; leave out to list them")
    sp.add_argument("--months", type=float, default=6)
    sp.add_argument("-o", "--out", help="save the newest image with hulls outlined (PNG)")
    sp.set_defaults(fn=cmd_berths)

    sp = sub.add_parser("sharp", help="every sub-metre image of a point, and YOLO on the best one")
    sp.add_argument("where", help="lat,lon or a place")
    sp.add_argument("--no-yolo", action="store_true")
    sp.set_defaults(fn=cmd_sharp)
