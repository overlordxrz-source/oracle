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


def _place(where: str) -> tuple[float, float, str]:
    from ..gazetteer import gazetteer

    try:
        la, lo = (float(v) for v in where.split(","))
        return la, lo, f"{la:.4f}, {lo:.4f}"
    except ValueError:
        pass
    p = gazetteer().find(where) or gazetteer().locate(where)
    if p is None:
        sys.exit(f"don't know where {where!r} is; give lat,lon")
    return p.lat, p.lon, p.label


def cmd_tripwire(a: argparse.Namespace) -> None:
    from . import tripwire

    if not a.offline:
        print("catching up on the last days ...", file=sys.stderr)
        tripwire.refresh()
    d = tripwire.assess()
    print(f"Chance that this many people are killed in the next {d['horizon_days']} days (news to {d['until']}, deaths known to {d['deaths_until']})\n")
    print(f"{'':28}{'25+':>6}{'100+':>6}{'400+':>6}   week ago")
    for r in d["hotspots"][: a.limit]:
        print(f"{r['name']:<28}{r['p25']:>6.0%}{r['p100']:>6.0%}{r['p400']:>6.0%}   {r['p100_week_ago']:.0%}")
        for o in r["unusual"]:
            print(f"{'':30}! {o['text']}")
    t, k = d["report"]["toll"]["100"], d["report"]["alarm"]
    print(f"\nRecord on {d['report']['tested'][0]} to {d['report']['tested'][1]}, never seeing the future: AUC {t['auc']}, Brier {t['brier']} (always saying the average: {t['brier_base_rate']}).")
    print(f"The '!' lines alone are a weak alarm: they led on the day before {k['share']:.0%} of {k['onsets']} sudden escalations, against {k['luck']:.0%} by luck.")


def cmd_dark(a: argparse.Namespace) -> None:
    from ..imagery import NoData
    from .db import LiveDB
    from .waters import WATERS, hunt_water

    if a.water not in WATERS:
        for w in WATERS.values():
            print(f"{w.key:<14} {w.name:<30} {w.why}{'' if w.keyless else '  (needs a free aisstream.io key)'}")
        sys.exit(f"\nunknown water {a.water!r}" if a.water else 0)
    try:
        d = hunt_water(LiveDB(), a.water, a.passes)
    except NoData as exc:
        sys.exit(str(exc))
    for h in d["hunts"]:
        print(h["text"])
        for x in sorted((x for x in h["hulls"] if x["status"] == "dark"), key=lambda x: -x["length_m"]):
            print(f"  {x['length_m']:>4.0f} m  {x['lat']:.4f}, {x['lon']:.4f}  nearest broadcast {(x['nearest_m'] or 0) / 1000:.1f} km away")
    for t in d["followed"]:
        print(f"  followed over {t['n']} passes: {t['length_m']} m hull, same ship with probability {t['p']:.0%}")
    if not d["listening"]:
        print("Broadcasts are only recorded while `oracle serve` runs. Leave it on, and the next pass can be judged.")


def cmd_blast(a: argparse.Namespace) -> None:
    from ..blast import detect_damage
    from ..geo import AOI
    from ..imagery import NoData
    from ..models import parse_dt
    from .cue import image_path, save_blast

    lat, lon, label = _place(a.where)
    try:
        b = detect_damage(AOI.from_point(lat, lon, a.radius, label), parse_dt(a.date))
    except NoData as exc:
        sys.exit(str(exc))
    print(f"{label}\n{b.sentence()}")
    for x in b.blobs[:8]:
        print("  " + ", ".join(f"{k} {v}" for k, v in x.items() if k in ("lat", "lon", "area_ha")))
    print(f"picture: {image_path(save_blast(b), 'after')}")


def cmd_clip(a: argparse.Namespace) -> None:
    from ..clip import check
    from ..models import parse_dt

    if not Path(a.file).is_file():
        sys.exit(f"no such file: {a.file}")
    lat = lon = None
    if a.where:
        lat, lon, label = _place(a.where)
        print(f"claimed place: {label}")
    rep = check(a.file, lat, lon, parse_dt(a.when) if a.when else None, exact="T" in (a.when or "") or ":" in (a.when or ""), shadow=a.shadow)
    mark = {"fits": "+", "contradicts": "X", "unclear": "?", "note": "i"}
    for c in rep.checks:
        print(f" {mark[c.status]} {c.name:<9} {c.text}")
    print(f"\n{rep.verdict}")


def cmd_night(a: argparse.Namespace) -> None:
    from . import night
    from .hub import Hub

    h = Hub(cue=False)
    if not a.last:
        print("reading the live feeds, then working through the open questions (a few minutes) ...", file=sys.stderr)
        h.once(timeout=55)
        b = night.shift(h, progress=lambda s: print(f"  {s}", file=sys.stderr), use_llm=not a.plain)
    else:
        b = next(iter(h.db.get("nights") or []), None)
        if b is None:
            sys.exit("no night shift has run yet")
    h.stop()
    print((b["prose"] + "\n\n" if b["prose"] else "") + b["text"])


def register(sub) -> None:
    sp = sub.add_parser("tripwire", help="how deadly will the next two weeks be, in 29 hotspots, and what is off normal")
    sp.add_argument("-n", "--limit", type=int, default=29)
    sp.add_argument("--offline", action="store_true", help="use the history already on disk")
    sp.set_defaults(fn=cmd_tripwire)

    sp = sub.add_parser("dark", help="ships radar sees that aren't broadcasting, in a watched strait")
    sp.add_argument("water", nargs="?", help="leave out to list them")
    sp.add_argument("--passes", type=int, default=1, help="how many radar passes, to follow hulls between them")
    sp.set_defaults(fn=cmd_dark)

    sp = sub.add_parser("blast", help="which buildings changed for good after a date (radar, night and cloud don't matter)")
    sp.add_argument("where", help="lat,lon or a place")
    sp.add_argument("date", help="day of the strike, quake or explosion")
    sp.add_argument("-r", "--radius", type=float, default=2.0, help="km (0.5 to 4)")
    sp.set_defaults(fn=cmd_blast)

    sp = sub.add_parser("clip", help="could this photo or video be from where and when they say?")
    sp.add_argument("file")
    sp.add_argument("--where", help="claimed place: lat,lon or a name")
    sp.add_argument("--when", help="claimed time, e.g. 2025-06-13T04:30+03:00, or just a date")
    sp.add_argument("--shadow", type=float, help="shadow length divided by the height of what casts it")
    sp.set_defaults(fn=cmd_clip)

    sp = sub.add_parser("night", help="work through the open questions now and print the morning brief")
    sp.add_argument("--last", action="store_true", help="only print the newest one")
    sp.add_argument("--plain", action="store_true", help="no language model")
    sp.set_defaults(fn=cmd_night)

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
