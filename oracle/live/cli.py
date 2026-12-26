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


def cmd_listen(a: argparse.Namespace) -> None:
    from ..models import parse_dt
    from ..shockwave import listen

    lat, lon, label = _place(a.where)
    print(f"listening around {label} ...", file=sys.stderr)
    h = listen(lat, lon, parse_dt(a.when), a.minutes, a.search)
    print(h.sentence())
    if h.air and h.air["arrays"]:
        print("Heard through the air too." if h.air["heard"] else "Not heard through the air, which proves little: the wind decides.")
    for s in h.heard_by[: a.limit]:
        print(f"  {s['station']:<10} {s['km']:>4} km  {'P ' if s['p'] else '  '}{'S' if s['s'] else ''}")


def cmd_pulse(a: argparse.Namespace) -> None:
    from ..pulse import assess

    try:
        d = assess(a.country, a.years)
    except ValueError as exc:
        sys.exit(str(exc))
    print(f"{d['country']}: {d['counts'].get('cold', 0)} cold, {d['counts'].get('running', 0)} running, {d['counts'].get('unreadable', 0)} too faint to judge")
    for r in d["sites"]:
        if r["state"] == "unreadable" or (r["state"] == "running" and not a.all):
            continue
        beat = "".join(" .:-=+*#%@"[min(int(v / 3.1), 9)] for v in r["beat"])
        print(f"  {r['state']:<8}{r.get('last_seen', ''):<12}{r['lat']:>8.3f},{r['lon']:>8.3f}  {beat}  {r['name'] or r['place']}")
    print(d["note"])


def cmd_ripple(a: argparse.Namespace) -> None:
    from .ripple import assess

    d = assess(a.kind)
    print(f"Ships through the world's straits, {a.kind}, to {d['until']} ({d['source']})")
    for r in d["off_normal"]:
        print(f"  {r['strait']:<24}{r['change']:>+6.0%}  {r['now']:.0f} a day against {r['usual']:.0f} usual, for {r['weeks']} weeks")
    if not d["off_normal"]:
        print("  nothing far from normal")
    print("Moved together before, beyond chance:")
    for x in d["links"]:
        print(f"  {x['from']} / {x['to']}: {x['r']:+.2f}" + (f", {x['lag_weeks']} weeks later" if x["lag_weeks"] else ""))


def cmd_odds(a: argparse.Namespace) -> None:
    from . import odds
    from .hub import Hub

    h = Hub(cue=False)
    try:
        odds.update(h)
        if a.forecast:
            q = next((q for q in h.db.get("odds")["questions"] if q["id"] == a.forecast), None)
            if q is None:
                sys.exit(f"{a.forecast} isn't on the board")
            h.once(timeout=55)
            try:
                f = odds.forecast(h, q)
            except (RuntimeError, ValueError) as exc:
                sys.exit(str(exc))
            print(f"{f['question']}\n  Oracle {f['oracle']:.0%}, market {f['market']:.0%}\n  {f['why']}")
            return
        b = odds.board(h, a.limit)
    finally:
        h.stop()
    if b["jumps"]:
        print("Moved most since yesterday")
        for q in b["jumps"]:
            print(f"  {q['day_move']:>+5.0%} to {q['p']:>4.0%}  {q['question']}")
        print()
    for q in b["questions"]:
        o = f"{q['oracle']['oracle']:>4.0%}" if q["oracle"] else "   -"
        print(f"  market {q['p']:>4.0%}  oracle {o}  {q['id']:<14} {q['question']}")
    s = b["score"]
    print(f"\nScored so far: {s['closed']} closed questions, {s['open']} waiting. " + (f"Brier: Oracle {s['oracle']}, market {s['market']}." if s["enough"] else f"No verdict before {s['need']}."))


def cmd_blackbox(a: argparse.Namespace) -> None:
    from ..models import parse_dt
    from .blackbox import BlackBox
    from .db import LiveDB

    db = LiveDB()
    box = BlackBox(Path(db.path).with_name("blackbox.db"))
    db.close()
    try:
        if a.do == "verify":
            v = box.verify()
            print(f"{v['checked']} entries, chain intact, head {v['head']}" if v["ok"] else f"BROKEN at entry {v['broken_at']}: something before or at it was changed")
            sys.exit(0 if v["ok"] else 1)
        if a.do == "export":
            r = box.export(a.arg or "oracle-events.jsonl", a.after, a.kind)
            print(f"{r['written']} events to {r['file']}; next time use --after {r['next_after']}")
        elif a.do == "at":
            if not a.arg:
                sys.exit("give the moment, e.g. oracle blackbox at 2026-12-24T18:00Z")
            t = parse_dt(a.arg).timestamp()
            rows = box.as_of(t, t - 48 * 3600, "situation")
            for e in sorted(rows, key=lambda e: -e["data"]["severity"] * e["data"]["confidence"])[:20]:
                print(f"  {e['data']['confidence']:.0%}  {e['data']['title']}  ({e['data']['place']})")
            if not rows:
                print("Oracle had recorded nothing by then.")
        elif a.do == "anchor":
            try:
                r = box.anchor()
            except RuntimeError as exc:
                sys.exit(str(exc))
            print(f"entry {r['entries']} witnessed by {r['by']}\nkeep both files: {r['file']} and {r['proof']}")
        else:
            h = box.head()
            print(f"{h['entries']} entries, head {h['head']}, in {box.path}")
    finally:
        box.close()


def cmd_ear(a: argparse.Namespace) -> None:
    from ..ear import confirm
    from ..models import parse_dt

    lat, lon, label = _place(a.where)
    d = confirm(lat, lon, parse_dt(a.when), a.slack)
    print(f"{label}: {'heard through the air' if d['heard'] else 'not heard above the usual noise'} (chance it is luck: {d['p']:.1%})")
    for h in d["arrays"]:
        got = f"{h['heard_s']:.0f} s of sound from {h['from_deg']:.0f} deg at {h['arrival'][11:19]}" if h["arrival"] else "nothing from that direction"
        print(f"  {h['array']:<26}{h['km']:>5.0f} km, expected from {h['bearing']:.0f} deg: {got}; usually {h['usual_s']:.0f} s")
    if d["note"]:
        print(d["note"])


def cmd_launch(a: argparse.Namespace) -> None:
    from datetime import timedelta

    from .. import launch as L
    from ..models import parse_dt

    if a.pad == "list" or a.pad not in L.PADS or not a.when:
        for k, p in L.PADS.items():
            print(f"  {k:<13}{p[0]}")
        return
    t = parse_dt(a.when)
    got = [p for p in L.look(a.pad, t - timedelta(minutes=1), t + timedelta(minutes=a.minutes)) if L.believable(p)]
    print(f"{L.PADS[a.pad][0]}: " + (f"plume seen in {len(got)} pictures" if got else "no plume seen. It may have fallen between two pictures."))
    for p in got:
        print(f"  {p.t}  {p.sat} {p.scene:<6} {p.vapour_k:.0f} K warmer in the vapour band, {p.heat_k:.0f} K in heat, {p.km_from_pad:.0f} km from the pad")


def cmd_orbits(a: argparse.Namespace) -> None:
    from ..orbit import Elements, survey

    el = Elements()
    el.pull()
    d = survey(el)
    el.close()
    print(f"{d['satellites']} satellites, newest orbit {d['record']['newest']}")
    print("Beside someone else's:")
    for p in d["pairs"]:
        if p["state"] or a.all:
            print(f"  {p['a'][:28]:<29}{p['a_owner']:<6}beside {p['b'][:28]:<29}{p['b_owner']:<6}{p['min_km']:>6.0f} km at closest today")
    print("State craft changing slot:")
    for m in d["moving"]:
        print(f"  {m['name'][:28]:<29}{m['owner']:<6}{m['deg_per_day']:+.1f} degrees a day, now over {m['lon']:.0f} E")
    print("Engine burns:" if d["burns"] else "Engine burns: none yet. They need about a week of recorded orbits.")
    for b in d["burns"][:25]:
        print(f"  {b['when']}  {b['name'][:28]:<29}{b['da_m']:+8.0f} m  {b['dv_ms']:.2f} m/s")


def cmd_radar(a: argparse.Namespace) -> None:
    from ..radarweather import survey

    for r in survey():
        s = "".join(" .:-=+*#%@"[min(int(x["share"] * 25), 9)] if x["moments"] else "?" for x in r["readings"])
        print(f"  {r['region'][:40]:<41}{s}  {(r.get('now') or 0):>5.1%} (usual {(r.get('usual') or 0):.1%})  {r['state']}")


def cmd_rules(a: argparse.Namespace) -> None:
    from . import crucible

    b = crucible.board(crucible.update())
    t, sh = b["tally"], b["report"]["shuffled"]
    print(f"{t['tried']} rules written, {t['kept']} earned their place, {t['dropped']} dropped, {t['on_trial']} on trial.")
    print(f"On shuffled history the same loop keeps {sh['kept_mean']} on average and {sh['kept_max']} at most, so about half of these are luck.")
    for r in b["rules"][: a.limit]:
        print(f"  {r['text']}. Fired {r['fired']} times, came true {r['came_true']}, usual would be {r['usual_would_be']}.")


def cmd_flash(args) -> None:
    from . import flashpoint, odds
    from .hub import hub, ready_hub

    h = hub() if not args.country else ready_hub()
    if not args.country:
        if not h.db.get("odds"):
            odds.update(h)
        for r in flashpoint.board(h, 20):
            print(f"{r['country']:<24} {r['p']:>4.0%}  {r['day_move'] * 100:+4.0f} pt  {r['question']}")
        return
    d = flashpoint.assess(h, " ".join(args.country))
    print(f"{d['country'].upper()}: {d['verdict']}. {d['line']}\n")
    if q := d["talk"]["lead"]:
        print(f"talk      {q['question']} {q['p']:.0%} ({q['by']})")
        if r := d["talk"]["record"]:
            print(f"          of {r['asked']} past questions priced like this, {r['came_true']} came true")
    for k, rows in (("fighting", d["fighting"]), ("reported", d["movement"]["reported"]), ("talk", d["talk"]["stories"])):
        for x in rows[:4]:
            print(f"{k:<9} {x['title']} ({x['outlets']})")
    for x in d["movement"]["sensed"]:
        print(f"sensed    {x}")
    print("blind to  " + "; ".join(d["blind"]))


def cmd_coast(args) -> None:
    from ..detect import hull_p
    from ..gazetteer import gazetteer
    from ..imagery import NoData
    from ..plain import proper
    from ..sweep import sweep

    try:
        r = sweep(proper(" ".join(args.where)), args.days)
    except NoData as exc:
        raise SystemExit(str(exc)) from None
    print(f"{len(r.hits)} ships of 90 m or more off {r.name}, {len(r.scenes)} pictures, {r.seconds:.0f} s")
    for x in r.hits:
        d = x.ship
        way = f"heading {d.course_deg:03.0f}" if d.course_deg is not None else ""
        near = gazetteer().near(d.lat, d.lon)[0]
        print(f"{d.lat:9.4f} {d.lon:10.4f}  {d.length_m:4.0f} x {d.width_m:3.0f} m  {hull_p(d) or 0:4.0%}  {x.scene.datetime:%d %b %H:%M}  {way:<12} {near}")
    print(f"{r.cloudy} of {r.tiles} map squares too cloudy, {r.skipped} left out for time, {r.unchecked} fainter spots not checked")


def register(sub) -> None:
    sp = sub.add_parser("flash", help="is a strike or invasion about to happen to a country, or is it only talk?")
    sp.add_argument("country", nargs="*", help="leave out for the countries people are betting on")
    sp.set_defaults(fn=cmd_flash)

    sp = sub.add_parser("coast", help="every big ship off a whole country, sea or strait, from the newest clear pictures")
    sp.add_argument("where", nargs="+")
    sp.add_argument("--days", type=float, default=10)
    sp.set_defaults(fn=cmd_coast)

    sp = sub.add_parser("listen", help="did seismometers feel an explosion near here around this time?")
    sp.add_argument("where", help="lat,lon or a place")
    sp.add_argument("when", help="roughly when, UTC, e.g. 2020-08-04T15:05Z")
    sp.add_argument("--minutes", type=float, default=10, help="search this long either side (default 10)")
    sp.add_argument("--search", type=float, default=60, help="km around the place (default 60)")
    sp.add_argument("-n", "--limit", type=int, default=12)
    sp.set_defaults(fn=cmd_listen)

    sp = sub.add_parser("pulse", help="which plants in a country went cold, seen by their heat from orbit")
    sp.add_argument("country")
    sp.add_argument("--years", type=int, default=5)
    sp.add_argument("--all", action="store_true", help="list the running ones too")
    sp.set_defaults(fn=cmd_pulse)

    sp = sub.add_parser("ripple", help="straits far from their normal traffic, and which others move with them")
    sp.add_argument("kind", nargs="?", default="all", choices=["all", "tankers", "containers"])
    sp.set_defaults(fn=cmd_ripple)

    sp = sub.add_parser("odds", help="prediction markets on world events beside Oracle's own sealed forecasts")
    sp.add_argument("--forecast", metavar="ID", help="have Oracle forecast this question now (needs a language model)")
    sp.add_argument("-n", "--limit", type=int, default=25)
    sp.set_defaults(fn=cmd_odds)

    sp = sub.add_parser("ear", help="was a blast heard through the air, by open microphone arrays in Eastern Europe?")
    sp.add_argument("where", help="lat,lon or a place")
    sp.add_argument("when", help="when it happened, UTC")
    sp.add_argument("--slack", type=float, default=3, help="how unsure the time is, in minutes (default 3)")
    sp.set_defaults(fn=cmd_ear)

    sp = sub.add_parser("launch", help="did a weather satellite see a rocket leave this pad?")
    sp.add_argument("pad", help="a pad, e.g. canaveral, wenchang, northkorea; 'list' shows all")
    sp.add_argument("when", nargs="?", help="liftoff or a little before, UTC")
    sp.add_argument("--minutes", type=float, default=9)
    sp.set_defaults(fn=cmd_launch)

    sp = sub.add_parser("orbits", help="satellites sitting beside someone else's, changing slot, or burning their engines")
    sp.add_argument("--all", action="store_true", help="list ordinary neighbours too")
    sp.set_defaults(fn=cmd_orbits)

    sp = sub.add_parser("radar", help="how loud each region's military-band radars are, against its own past")
    sp.set_defaults(fn=cmd_radar)

    sp = sub.add_parser("rules", help="the rules Oracle wrote about the world, and how its bets on them are going")
    sp.add_argument("-n", "--limit", type=int, default=15)
    sp.set_defaults(fn=cmd_rules)

    sp = sub.add_parser("blackbox", help="the tamper-evident record of what Oracle knew and when")
    sp.add_argument("do", nargs="?", default="status", choices=["status", "verify", "at", "export", "anchor"])
    sp.add_argument("arg", nargs="?", help="at: a moment. export: the file to write")
    sp.add_argument("--after", type=int, default=0, help="export: only entries after this number")
    sp.add_argument("--kind", default="", help="export: only this kind, e.g. signal.quake, forecast")
    sp.set_defaults(fn=cmd_blackbox)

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
