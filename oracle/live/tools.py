"""The agent's view of the live world: small, cheap tools that return cited evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

from ..gazetteer import distance_km, gazetteer
from ..launch import PADS
from ..models import Scene
from .db import days_ago
from .fusion import tokens as words

_NONE: dict = {}


def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


_S, _N = {"type": "string"}, {"type": "number"}
LIVE_TOOLS: list[dict] = [
    {
        "name": "sweep_ships",
        "description": "Every big ship (90 m and up) in open water off a whole country, sea or strait, from the newest clear Sentinel-2 pictures, with a close-up "
        "of each. Use it for 'ships off Cuba'; use detect_ships for one port. Can't name ships or see through cloud. 30-80 s.",
        "input_schema": _schema({"where": _S, "days": _N}, ["where"]),
    },
    {
        "name": "flashpoint",
        "description": "Is a strike or invasion about to happen to a country, or is it only talk? Sets what people say (prediction markets, headlines) against what "
        "moves (warships, military aircraft, GPS interference, internet), with a verdict and what can't be seen. 10-25 s.",
        "input_schema": _schema({"country": _S}, ["country"]),
    },
    {
        "name": "world_now",
        "description": "What is happening right now: ranked, corroborated situations fused from newsrooms, GDELT, fires seen from orbit, "
        "quakes, outages, GPS jamming and military aircraft. Optional place and/or topic filter. Instant; use it first.",
        "input_schema": _schema(
            {"where": _S, "topic": {**_S, "description": "words, e.g. 'tanker attack'"}, "radius_km": _N, "limit": _N}, []
        ),
    },
    {
        "name": "situation",
        "description": "One situation in full: all reports with outlets, sensor evidence, satellite look, next passes.",
        "input_schema": _schema({"id": _S}, ["id"]),
    },
    {
        "name": "news_search",
        "description": "Search the headlines Oracle has collected (weeks back) by words and/or place.",
        "input_schema": _schema({"query": _S, "where": _S, "days": _N}, []),
    },
    {
        "name": "find_warships",
        "description": "Where US Navy carriers and big amphibious ships were last reported (USNI Fleet Tracker), with age and uncertainty. "
        "Optional ship name, hull number or region.",
        "input_schema": _schema({"query": _S}, []),
    },
    {
        "name": "watch_harbor",
        "description": "Satellite census of a naval harbour from Sentinel-2: which berths hold big hulls on each clear day, their size, and "
        "arrival/departure brackets. Works for Norfolk, Yokosuka, San Diego (North Island), Bremerton, Sasebo, Pearl Harbor, "
        "Toulon, Severomorsk, Sevastopol, Dalian, Yulin, Bandar Abbas and others. 10-30 s.",
        "input_schema": _schema({"harbor": _S, "months": _N}, ["harbor"]),
    },
    {
        "name": "aircraft_now",
        "description": "Military aircraft broadcasting ADS-B right now, worldwide or near a place: type, role, height, speed. Many don't broadcast.",
        "input_schema": _schema(
            {"where": _S, "radius_km": _N, "role": {**_S, "description": "tanker, surveillance, bomber, fighter, transport"}}, []
        ),
    },
    {
        "name": "sharpest_look",
        "description": "The sharpest free picture of a point (2 cm to 1 m where it exists, dated) and YOLO's count of aircraft, ships, "
        "and tanks on it. Counting cars too (cars: true) is much slower. 5-60 s.",
        "input_schema": _schema({"where": _S, "cars": {"type": "boolean"}}, ["where"]),
    },
    {
        "name": "tripwire",
        "description": "Forecast for 29 conflict hotspots: calibrated chance that 25/100/400+ people are killed in the next 14 days, and which senses "
        "(news, GPS jamming, outages, shipping) are off that place's normal. Leave where empty for the ranking.",
        "input_schema": _schema({"where": _S}, []),
    },
    {
        "name": "dark_ships",
        "description": "Ships radar saw that weren't broadcasting (AIS off), in watched straits: Gulf of Finland, Hormuz, Fujairah, Bab el-Mandeb, "
        "Kerch, Novorossiysk, Laconian Gulf, Malta, Johor, Taiwan Strait. Fresh hunt takes 30-90 s.",
        "input_schema": _schema({"water": _S, "fresh": {"type": "boolean"}}, ["water"]),
    },
    {
        "name": "blast_radar",
        "description": "Did buildings in a 2 km circle change for good after a date? Radar, works at night and through cloud, any year since 2016. "
        "Needs about two weeks of passes after the date. date = YYYY-MM-DD of the strike, quake or explosion. 20-60 s.",
        "input_schema": _schema({"where": _S, "date": _S, "radius_km": _N}, ["where", "date"]),
    },
    {
        "name": "listen_for_blast",
        "description": "Did public seismometers feel an explosion near a place around a time? Gives second, place, magnitude, or how big a blast would have "
        "been heard. Any date since about 2000. Only large blasts carry (depots, ports, big bombs; not shells or drones). time = ISO UTC. 10-40 s.",
        "input_schema": _schema({"where": _S, "time": _S, "minutes": _N}, ["where", "time"]),
    },
    {
        "name": "plant_heat",
        "description": "Steelworks, coke plants, smelters and flares in a country judged by their heat from orbit: which went cold, and the last day they glowed. "
        "Archive ends some months back; the answer says when.",
        "input_schema": _schema({"country": _S}, ["country"]),
    },
    {
        "name": "shipping_ripple",
        "description": "Which of the world's 28 straits and canals carry far more or fewer ships than normal now, for how long, and which others have moved with them.",
        "input_schema": _schema({"kind": {**_S, "enum": ["all", "tankers", "containers"]}}, []),
    },
    {
        "name": "market_odds",
        "description": "What prediction markets say about world events (crowd probabilities) and which jumped since yesterday. A price is an opinion, not evidence.",
        "input_schema": _schema({"topic": _S}, []),
    },
    {
        "name": "heard_in_air",
        "description": "Was a blast in or near Eastern Europe heard by open infrasound arrays (Romania, Hungary, Germany)? A second, independent sense beside "
        "listen_for_blast. Silence proves little: the winds decide. time = ISO UTC. 20-60 s.",
        "input_schema": _schema({"where": _S, "time": _S, "minutes_unsure": _N}, ["where", "time"]),
    },
    {
        "name": "rocket_plume",
        "description": "Did a weather satellite see a rocket leave a launch site at a time? Americas and East Asia only, incl. North Korea. Many launches fall "
        "between pictures, so no plume proves nothing. time = liftoff, ISO UTC. 10-40 s.",
        "input_schema": _schema({"pad": {**_S, "enum": list(PADS)}, "time": _S}, ["pad", "time"]),
    },
    {
        "name": "orbit_watch",
        "description": "Satellites sitting close to another country's now, state satellites changing slot, and recent engine burns, from public orbits.",
        "input_schema": _schema({}, []),
    },
    {
        "name": "radar_weather",
        "description": "How much military-band radar noise each of 16 whole regions makes, against its own past, from Sentinel-1. Never gives positions of radars.",
        "input_schema": _schema({}, []),
    },
    {
        "name": "learned_rules",
        "description": "Rules Oracle wrote itself about what follows what in the world, tested by weekly bets. Leads only: about half are luck.",
        "input_schema": _schema({"topic": _S}, []),
    },
    {
        "name": "world_as_known",
        "description": "What Oracle had recorded about the world by a past moment, with nothing learned later mixed in. time = ISO UTC. Only covers times Oracle was running.",
        "input_schema": _schema({"time": _S, "topic": _S}, ["time"]),
    },
]


# What YOLO's training labels are called in plain words.
YOLO_NAMES = {"plane": "aircraft", "small vehicle": "car", "large vehicle": "truck", "storage tank": "tank"}


def _flown_text(s: Scene) -> str:
    return "date unknown" if s.date == "undated" else f"flown {s.date}"


def _compass(deg: float) -> str:
    return ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[round(deg / 45) % 8]


@dataclass
class _Spot:
    lat: float
    lon: float
    length_m: float


class LiveTools:
    """Mixed into ``oracle.tools.Toolbox``."""

    def _esri(self, w: dict, lat: float, lon: float, where: str) -> None:
        when = str(w.get("captured") or w.get("date") or "undated")
        credit = "Esri, Maxar/Vantor, Earthstar Geographics"
        self.add("reference", "sharpest_look", f"{where}: Esri's view, {when}" + (f", {w['resolution']:g} m a pixel" if isinstance(w.get("resolution"), (int, float)) else ""), lat=lat, lon=lon, links={"tiles": w["tiles"]},
                 data={"zoom": 19, "credit": credit, "date": when, "title": where})  # fmt: skip

    def _street_view(self, lat: float, lon: float, where: str) -> Scene | None:
        """The sharpest picture shown straight from its owner's map server. Returns the aerial photo, if there is one."""
        from datetime import timedelta

        from ..geo import AOI
        from ..search import search
        from ..sources import SOURCES
        from .sharp import wayback

        now = datetime.now(timezone.utc)
        best = None
        try:
            r = search(AOI.from_point(lat, lon, 0.5), now - timedelta(days=30), now + timedelta(minutes=1), sources=[k for k in SOURCES if k.startswith("ortho")])
            best = min(r.scenes, key=lambda s: s.gsd, default=None)
        except Exception:  # noqa: BLE001 - an extra picture, never a reason to fail
            pass
        if best:
            tiles, when, zoom, credit = best.render.hrefs[0], best.date, best.extra["max_zoom"], best.attribution
            gsd = best.gsd
        else:
            w = wayback(lat, lon)
            if not w or not w.get("tiles"):
                return None
            self._esri(w, lat, lon, where)
            return None
        self.add("reference", "sharpest_look", f"{where}: sharpest picture to look at, {when}" + (f", {gsd:g} m a pixel" if isinstance(gsd, (int, float)) else ""),
                 lat=lat, lon=lon, links={"tiles": tiles}, data={"zoom": zoom, "credit": credit, "date": when, "title": where})  # fmt: skip
        return best

    def _hub(self):
        from .hub import ready_hub

        return ready_hub()

    def _spot(self, where: str) -> tuple[float, float, str, float]:
        p = gazetteer().find(where) or gazetteer().locate(where)
        if p:
            return p.lat, p.lon, p.label, p.radius_km
        aoi = self._aoi(where, None, 5, 300)
        lat, lon = aoi.center
        return lat, lon, where, 20.0

    def t_world_now(
        self, where: str | None = None, topic: str | None = None, radius_km: float | None = None, limit: float | None = None
    ) -> dict:
        h = self._hub()
        sits = list(h.situations)
        area = ""
        if where:
            lat, lon, label, r = self._spot(where)
            reach = radius_km or max(r * 1.3, 150)
            near = [s for s in sits if distance_km(lat, lon, s.lat, s.lon) <= reach + min(s.radius_km, 300)]
            near += [
                s for s in sits if s not in near and label.split(",")[0].lower() in f"{s.title} {s.place} {s.country}".lower()
            ]
            sits, area = near, label
        if topic:
            want = set(words(topic))
            hit = [
                s for s in sits if want & set(words(f"{s.title} {s.layer} {s.place} " + " ".join(r["title"] for r in s.reports)))
            ]
            sits = hit or (sits if where else [])
        out = []
        for s in sorted(sits, key=lambda s: -s.score)[: int(limit or 8)]:
            look = (
                (s.imagery or {}).get("text")
                if (s.imagery or {}).get("status") in ("confirmed", "likely", "nothing", "context")
                else None
            )
            text = f"{s.title} ({s.place or f'{s.lat:.1f}, {s.lon:.1f}'}; last report {s.last:%d %b %H:%M} UTC; confidence {s.confidence:.0%}; {s.why})"
            e = self.add(
                "report" if s.reports else "observation", "world_now", text + (f". Satellite look: {look}" if look else ""), time=s.last.isoformat(),
                lat=s.lat, lon=s.lon, data={"situation": s.id, "score": round(s.score, 2)}, links={"source": (s.reports or [{}])[0].get("url", "")},
            )  # fmt: skip
            out.append(
                {
                    "evidence": e,
                    "id": s.id,
                    "kind": s.layer,
                    "text": text,
                    "satellite": look,
                    "lat": round(s.lat, 3),
                    "lon": round(s.lon, 3),
                }
            )
        return {
            "area": area or "world",
            "situations": out,
            "note": "Reports are claims by news outlets; sensors nearby in time and space are support, not proof.",
        }

    def t_situation(self, id: str) -> dict:  # noqa: A002 - the tool's argument name
        s = self._hub().situation(id)
        if s is None:
            raise KeyError("no such situation; call world_now for current ids")
        reps = []
        for r in s.reports[:8]:
            e = self.add(
                "report",
                "situation",
                f"{r['outlet']}, {r['time'][:16]}: {r['title']}",
                time=r["time"],
                lat=s.lat,
                lon=s.lon,
                links={"source": r["url"]},
            )
            reps.append({"evidence": e, "outlet": r["outlet"], "title": r["title"], "summary": r["summary"][:200]})
        sens = []
        for x in s.sensors[:6]:
            e = self.add("observation", "situation", x["text"], lat=s.lat, lon=s.lon, data={"kind": x["kind"]})
            sens.append({"evidence": e, "kind": x["kind"], "text": x["text"]})
        look = s.imagery or _NONE
        if look.get("text"):
            e = self.add(
                "observation" if look.get("status") in ("confirmed", "likely") else "reference",
                "situation",
                "Satellite look: " + look["text"],
                lat=look.get("lat"),
                lon=look.get("lon"),
            )
            look = {"evidence": e, "status": look["status"], "text": look["text"], "passes": look.get("passes")}
        return {
            "title": s.title,
            "place": s.place,
            "confidence": round(s.confidence, 2),
            "surprise": round(s.surprise, 2),
            "why": s.why,
            "reports": reps,
            "sensors": sens,
            "satellite": look or None,
        }

    def t_news_search(self, query: str | None = None, where: str | None = None, days: float | None = None) -> dict:
        h = self._hub()
        rows = [s for s in h.db.signals(days_ago(min(days or 7, 45))) if s.source in ("news", "gdelt")]
        if where:
            lat, lon, label, r = self._spot(where)
            rows = [
                s
                for s in rows
                if distance_km(lat, lon, s.lat, s.lon) <= max(r, 60) + min(s.radius_km, 200)
                or label.split(",")[0].lower() in s.title.lower()
            ]
        want = set(words(query or ""))
        if want:
            rows = [
                s
                for s in rows
                if len(want & set(words(f"{s.title} {s.attrs.get('summary', '')} {s.place}"))) >= max(1, len(want) // 2)
            ]
        rows.sort(key=lambda s: (-len(want & set(words(s.title))), -s.trust, -s.time.timestamp()))
        out, seen = [], []
        for s in rows:
            t = set(words(s.title))
            if any(len(t & o) >= 0.7 * max(min(len(t), len(o)), 1) for o in seen):
                continue
            seen.append(t)
            e = self.add(
                "report",
                "news_search",
                f"{s.attrs.get('outlet') or s.source}, {s.time:%d %b}: {s.title} [{s.place}]",
                time=s.time.isoformat(),
                lat=s.lat,
                lon=s.lon,
                links={"source": s.url},
            )
            out.append(
                {"evidence": e, "date": f"{s.time:%Y-%m-%d}", "outlet": s.attrs.get("outlet"), "title": s.title, "place": s.place}
            )
            if len(out) >= 10:
                break
        return {"found": len(rows), "headlines": out}

    def t_find_warships(self, query: str | None = None) -> dict:
        h = self._hub()
        ships = h.ships
        if not ships:
            raise LookupError("the fleet tracker hasn't been read yet (no network?)")
        q = re.sub(r"[^a-z0-9 ]", " ", (query or "").lower())
        q_words = [
            w
            for w in q.split()
            if w
            not in (
                "uss",
                "us",
                "navy",
                "carrier",
                "carriers",
                "aircraft",
                "warship",
                "warships",
                "ship",
                "ships",
                "find",
                "me",
                "a",
                "the",
                "where",
                "is",
                "are",
            )
        ]
        if q_words:
            hit = [
                s
                for s in ships
                if any(
                    w in f"{s['name']} {s['hull']} {s['where']} {s['homeport']}".lower().replace("-", " ").split()
                    for w in q_words
                )
            ]
            ships = hit or ships
        out = []
        for s in ships[:12]:
            stale = f", {s['age_days']} days old" if s["age_days"] > 1 else ""
            reach = "" if s["status"] == "in port" else f"; could be up to {s['reach_km']:,} km away by now"
            verb = "in port," if s["status"] == "in port" else "in the"
            e = self.add("report", "find_warships", f"{s['name']} ({s['hull']}), {s['kind']}: {verb} {s['where']} as of {s['as_of']}{stale}{reach}", time=s["as_of"],
                         lat=s["lat"], lon=s["lon"], data={"hull": s["hull"], "status": s["status"], "where": s["where"]}, links={"source": s["url"]})  # fmt: skip
            out.append(
                {"evidence": e, **{k: s[k] for k in ("name", "hull", "kind", "status", "where", "as_of", "age_days", "reach_km")}}
            )
        return {
            "ships": out,
            "source": "USNI News Fleet and Marine Tracker",
            "note": "Regions, not live positions. Use watch_harbor to check a port from space.",
        }

    def t_watch_harbor(self, harbor: str, months: float | None = None) -> dict:
        from ..berths import census, find_harbor, remember

        hb = find_harbor(harbor)
        if hb is None:
            raise LookupError(f"no berth map for {harbor!r}; use detect_ships for other ports")
        c = remember(census(hb, months=min(max(months or 3, 1), 14)))
        look = c.latest
        if look is None:
            raise LookupError(f"no clear Sentinel-2 image of {hb.name} in the period")
        big = c.carriers(look)
        sizes = ", ".join(f"{x.length_m:.0f} x {x.width_m:.0f} m" for x in big)
        img = f"/api/live/berths/{c.id}/{look.scene.date}.png"
        head = (
            f"Sentinel-2, {look.time:%d %b %Y %H:%M} UTC, {hb.name}: {len(big)} carrier-size hull{'s' * (len(big) != 1)} at the berths"
            + (f" ({sizes})" if big else "")
            + f", {len(look.hulls)} over 90 m in all"
        )
        e0 = self.add(
            "observation",
            "watch_harbor",
            head,
            time=look.time.isoformat(),
            lat=hb.lat,
            lon=hb.lon,
            data={"census": c.id, "harbor": hb.name, "carriers": len(big)},
            links={"image": img},
        )
        runs = []
        for r in [r for r in c.timeline() if r.get("cls") == "carrier-size"][:6]:
            left = f"gone by {r['left_before']}" if r["left_before"] else "still there on the latest image"
            came = (
                f"arrived between {r['arrived_after']} and {r['first_seen']}"
                if r["arrived_after"]
                else f"present since at least {r['first_seen']}"
            )
            e = self.add(
                "derived",
                "watch_harbor",
                f"{hb.name}, berth {r['berth']}: {r['length_m']:.0f} m hull, {came}, {left}",
                lat=r["lat"],
                lon=r["lon"],
                links={"image": img},
            )
            runs.append({"evidence": e, "berth": r["berth"], "length_m": r["length_m"], "text": f"{came}, {left}"})
        return {
            "evidence": e0,
            "harbor": hb.name,
            "latest": head,
            "visits": runs,
            "note": "Size is measured; the name is not visible at 10 m. Match with find_warships.",
        }

    def t_aircraft_now(self, where: str | None = None, radius_km: float | None = None, role: str | None = None) -> dict:
        from .movers import air_around

        h = self._hub()
        ac = h.air.snapshot()
        label = "worldwide"
        if where:
            lat, lon, label, r = self._spot(where)
            reach = radius_km or max(r, 400)
            ac = [a for a in ac if distance_km(lat, lon, a["lat"], a["lon"]) <= reach]
            if reach <= 460:
                known = {a["id"] for a in ac}
                ac += [a for a in air_around(lat, lon, reach / 1.852) if a["mil"] and a["id"] not in known]
        if role:
            ac = [a for a in ac if a["role"] == role.lower().rstrip("s")]
        ac.sort(key=lambda a: ("tanker surveillance bomber fighter".find(a["role"]) < 0, a["type"]))
        t = datetime.now(timezone.utc)
        from ..gazetteer import near

        out = []
        for a in ac[:12]:
            place = near(round(a["lat"], 1), round(a["lon"], 1))[0]
            state = "on the ground" if a["ground"] else f"{a['alt_ft'] or 0:,.0f} ft, {a['kt'] or 0:.0f} kt"
            e = self.add(
                "observation",
                "aircraft_now",
                f"{a['type'] or 'aircraft'} ({a['role']}) {a['call'] or a['id']}: {place}, {state}, {t:%H:%M} UTC",
                time=t.isoformat(),
                lat=a["lat"],
                lon=a["lon"],
            )
            out.append({"evidence": e, "type": a["type"], "role": a["role"], "call": a["call"], "place": place, "state": state})
        e = self.add(
            "observation",
            "aircraft_now",
            f"{len(ac)} military aircraft broadcasting ADS-B {'near ' + label if where else label} at {t:%H:%M} UTC",
            time=t.isoformat(),
        )
        return {
            "evidence": e,
            "count": len(ac),
            "aircraft": out,
            "note": "Only aircraft that choose to broadcast, where volunteers have receivers. Absence means little.",
        }

    def t_sweep_ships(self, where: str, days: float | None = None) -> dict:
        from ..detect import hull_p
        from ..geo import AOI
        from ..imagery import NoData
        from ..sweep import sweep

        def label(d) -> str:
            way = f", heading {_compass(d.course_deg)}" if d.course_deg is not None else ""
            return f"ship, up to {d.length_m:.0f} m{way}" if d.underway else f"ship, {d.length_m:.0f} × {d.width_m:.0f} m"

        def on(kind: str, x: dict) -> None:
            if kind == "scan":
                s = x["scene"]
                self.store.add_scene(s)
                w, so, e, n = s.bbox
                f = self.frame(s, (so + n) / 2, (w + e) / 2, AOI(s.bbox).size_km()[1] * 1000, "scan", f"{len(x['spots'])} bright spots to check")
                for la, lo, m in x["spots"]:
                    self.box(f, _Spot(la, lo, m), "", None)
                f["done"] = 1.0
            elif kind == "ship":
                d, s = x["hit"].ship, x["hit"].scene
                f = self.frame(s, d.lat, d.lon, max(900, 2.2 * d.length_m), "close", "ship")
                self.box(f, d, label(d), hull_p(d), d.heading_deg, d.course_deg)
                f["done"] = 1.0

        try:
            r = sweep(where, days or 10, on)
        except NoData as exc:
            raise LookupError(str(exc)) from None
        span = f"{min(s.datetime for s in r.scenes):%d %b} to {max(s.datetime for s in r.scenes):%d %b}" if r.scenes else "no usable picture"
        head = f"{len(r.hits)} ship{'s' * (len(r.hits) != 1)} of 90 m or more in open water off {r.name}, on {len(r.scenes)} satellite pictures from {span}"
        e0 = self.add("derived", "sweep_ships", head, data={"count": len(r.hits), "pictures": len(r.scenes)})
        out = []
        for h in r.hits[:24]:
            d = h.ship
            near = gazetteer().near(d.lat, d.lon)[0]
            t = f"{label(d)}, {near}, {h.scene.datetime:%d %b %H:%M} UTC"
            f = next((f for f in self.frames if f["kind"] == "close" and f["scene"] == h.scene.id and abs(f["lat"] - d.lat) < 1e-4 and abs(f["lon"] - d.lon) < 1e-4), None)
            e = self.add("observation", "sweep_ships", t, time=h.scene.datetime.isoformat(), lat=d.lat, lon=d.lon, links={"chip": f["img"]} if f else {},
                         data={"title": label(d), "near": near, "length_m": d.length_m, "width_m": d.width_m, "course_deg": d.course_deg, "confidence": hull_p(d), "frame": f and f["id"]})  # fmt: skip
            out.append({"evidence": e, "text": t, "lat": round(d.lat, 4), "lon": round(d.lon, 4), "confidence": hull_p(d)})
        gaps = ["Free pictures at 10 m a pixel can measure a ship but not name it, and they are hours to days old."]
        if any(h.ship.underway for h in r.hits):
            gaps.append("A moving ship is measured with part of its wake, so its real length is shorter.")
        if r.cloudy:
            gaps.append(f"{r.cloudy} of {r.tiles} map squares were too cloudy.")
        if r.skipped or r.unchecked:
            gaps.append(f"To stay quick, {r.skipped} squares, mostly open ocean, were left out, and {r.unchecked} fainter spots weren't checked, so there can be more ships.")
        return {"evidence": e0, "ships": out, "gaps": gaps, "seconds": r.seconds}

    def t_flashpoint(self, country: str) -> dict:
        from .flashpoint import assess

        d = assess(self._hub(), country)
        q, talk, mv = d["talk"]["lead"], d["talk"], d["movement"]
        e0 = self.add("derived", "flashpoint", f"{d['country']}: {d['verdict']}. {d['line']}", lat=d["lat"], lon=d["lon"], data={"verdict": d["verdict"]})
        rows = []
        for x in d["fighting"][:3]:
            rows.append(self.add("report", "flashpoint", f"Fighting: {x['title']} ({x['outlets']} outlets)", time=x["last"], links={"source": x["url"]}))
        if q:
            t = f"{q['by']}: “{q['question']}” {q['p']:.0%}" + (f", {q['day_move'] * 100:+.0f} points in a day" if abs(q["day_move"]) >= 0.01 else "")
            if r := talk["record"]:
                t += f". Of {r['asked']} past questions priced {r['from']:.0%} to {min(r['to'], 1):.0%} six days before their deadline, {r['came_true']} came true"
            rows.append(self.add("reference", "flashpoint", t, links={"market": q["url"]}))
        rows += [self.add("report", "flashpoint", f"Reported: {x['title']} ({x['outlets']} outlet{'s' * (x['outlets'] != 1)})", time=x["last"], links={"source": x["url"]}) for x in mv["reported"][:4]]
        rows += [self.add("report", "flashpoint", f"Talk: {x['title']} ({x['outlets']} outlet{'s' * (x['outlets'] != 1)})", time=x["last"], links={"source": x["url"]}) for x in talk["stories"][:3]]
        for s in mv["ships"][:4]:
            rows.append(self.add("report", "flashpoint", f"{s['name']} ({s['kind']}) last reported in the {s['where']}, {s['km']:,} km away, {s['age_days']} days ago"))
        if not mv["ships"]:
            rows.append(self.add("reference", "flashpoint", "No US carrier or big amphibious ship is reported at sea within 1,500 km"))
        if a := mv["aircraft"]:
            usual = f", usually about {a['usual']:.0f}" if a["usual"] is not None else ", and Oracle has no record yet of what is usual there"
            rows.append(self.add("observation", "flashpoint", f"{a['military']} military aircraft among {a['all']} heard around {d['country']} now{usual}"))
        if j := mv["jamming"]:
            t = f"GPS trouble for {j['share']:.1%} of aircraft over it on {j['day']}, against {j['usual'] or 0:.1%} the week before"
            rows.append(self.add("observation", "flashpoint", t if j["share"] >= 0.001 else f"No GPS interference over it on {j['day']}", time=j["day"]))
        if n := mv["internet"]:
            rows.append(self.add("observation", "flashpoint", f"Internet outages: {n['hours']:.0f} hours in the last three days" if n["hours"] else "No internet outage in the last three days"))
        return {"evidence": e0, "verdict": d["verdict"], "line": d["line"], "facts": rows, "blind": d["blind"], "next_pictures": d["looks"], "country": d["country"], "cc": d["cc"]}

    def t_sharpest_look(self, where: str, cars: bool = False) -> dict:
        from collections import Counter

        from ..berths import HARBORS, find_harbor
        from ..geo import AOI
        from ..imagery import NoData
        from ..objdet import DetectorUnavailable, dedupe
        from ..observations import OTHER
        from . import aerial
        from .sharp import NAMES, dossier

        p = gazetteer().find(where)

        port = HARBORS.get(where) or (find_harbor(where) if re.search(r"\b(naval|navy|port|harbou?r|base|shipyard)\b", where, re.I) else None)
        if port:
            lat, lon = port.lat, port.lon
        elif p and p.kind in ("base", "city"):
            lat, lon = p.lat, p.lon
        else:
            try:
                lat, lon = self._aoi(where, None, 1, 5).center
            except ValueError:
                if not (p := gazetteer().locate(where)):
                    raise
                lat, lon = p.lat, p.lon  # "the old fort in Toulon": the town will do

        raw: dict[int, tuple[dict, list]] = {}

        def listen(f: dict):
            seen = raw.setdefault(f["id"], (f, []))[1]

            def on(new: list, share: float) -> None:
                seen.extend(new)
                for o in new:
                    if o.cls != OTHER:
                        self.box(f, o, YOLO_NAMES.get(o.attrs.get("label"), o.attrs.get("label") or o.cls), o.confidence, o.axis_deg)
                f["done"] = round(max(f["done"], share), 2)

            return on

        def watch(scene, aoi):
            self.store.add_scene(scene)
            return listen(self.frame(scene, lat, lon, max(aoi.size_km()) * 1000, "yolo", "YOLO is looking", px=1280))

        ortho = self._street_view(lat, lon, where)
        d = dossier(lat, lon, watch=watch, cars=cars)
        for f, seen in list(raw.values()):  # done: drop the doubles found in more than one pass
            f["boxes"] = []
            listen(f)(dedupe(list(seen)), 1.0)
        text, counts = d["text"], (d.get("census") or {}).get("counts", {})
        if not d.get("census") and ortho:
            text = f"The sharpest free picture is {ortho.attribution}'s aerial photo, {_flown_text(ortho)}"
            if ortho.source in aerial.OPEN:
                aoi = AOI.from_point(lat, lon, 0.75)
                f = self.frame(ortho, lat, lon, 1500, "yolo", "YOLO is looking")
                f |= {"img": "", "tiles": ortho.render.hrefs[0], "max_zoom": ortho.extra.get("max_zoom", 18), "time": ortho.date}
                self.frames[f["id"] - 1] = f
                try:
                    obs = aerial.look(ortho, aoi, listen(f))
                    counts = dict(Counter(o.cls for o in obs).most_common())
                    f["boxes"] = []
                    listen(f)(obs, 1.0)
                    n = ", ".join(f"{v} {NAMES.get(k, k)}" for k, v in counts.items())
                    text += f". YOLO counts {n}" if n else ". YOLO finds no aircraft, ships or tanks on it"
                except aerial.Blurred:
                    f["done"] = 1.0
                    text += ", but the mapping agency has pixelated this place on purpose, as France does with its military sites"
                    if (wb := d.get("wayback")) and wb.get("tiles"):
                        text += f". Esri's view, taken {wb.get('captured') or wb.get('date')}, is shown instead"
                        self._esri(wb, lat, lon, where)
                        for x in self.evidence.values():
                            if x.links.get("tiles") == ortho.render.hrefs[0]:
                                x.links = {}  # nothing to see in it
                except (DetectorUnavailable, NoData, ValueError) as exc:
                    f["done"] = 1.0
                    text += f". YOLO couldn't run on it: {exc}"
            text += "."
        img = f"/api/live/look/{d['census']['id']}/after" if d.get("census") else ""
        e = self.add("observation" if counts else "reference", "sharpest_look", text, lat=lat, lon=lon, links={"image": img} if img else {}, data={"counts": counts})
        wb = d.get("wayback") or {}
        return {
            "evidence": e,
            "text": text,
            "difference_from_earlier": d.get("difference"),
            "esri_view": {k: wb.get(k) for k in ("captured", "resolution", "sensor")},
            "scenes": [{k: s[k] for k in ("source", "gsd", "date")} for s in d["shots"][:6]],
        }

    def t_tripwire(self, where: str | None = None) -> dict:
        from . import tripwire

        a = tripwire.assess()
        rows = a["hotspots"]
        if where:
            w = where.lower()
            hit = [r for r in rows if w in r["name"].lower() or r["name"].lower() in w or r["key"] in w]
            if not hit:
                la, lo, _, _ = self._spot(where)
                hit = [r for r in rows if r["bbox"][0] <= lo <= r["bbox"][2] and r["bbox"][1] <= la <= r["bbox"][3]]
            if not hit:
                raise KeyError(f"{where} isn't one of the hotspots: " + ", ".join(r["name"] for r in rows))
            rows = hit[:3]
        out = []
        for r in rows[:8]:
            e = self.add("forecast", "tripwire", tripwire.sentence(r), time=a["until"], lat=r["lat"], lon=r["lon"], data={k: r[k] for k in ("p25", "p100", "p400")})
            out.append({"evidence": e, "text": tripwire.sentence(r)})
        t = a["report"]["toll"]["100"]
        k = a["report"]["alarm"]
        return {
            "hotspots": out, "data_until": a["until"], "deaths_known_until": a["deaths_until"],
            "record": f"Replayed {a['report']['tested'][0]} to {a['report']['tested'][1]}: AUC {t['auc']}, Brier {t['brier']} against {t['brier_base_rate']} for always saying the average. "
            f"'Off its normal' alone is a weak alarm: right before {k['share']:.0%} of sudden escalations, against {k['luck']:.0%} by luck.",
        }  # fmt: skip

    def t_dark_ships(self, water: str, fresh: bool = False) -> dict:
        from .hub import hub
        from .waters import WATERS, hunt_water

        w = water.lower()
        key = next((k for k, x in WATERS.items() if w == k or w in x.name.lower() or x.name.lower() in w), None)
        key = key or next((k for k, x in WATERS.items() if set(words(water)) & set(words(x.name + " " + x.why))), None)
        if key is None:
            raise KeyError("not a watched water; choose one of: " + ", ".join(x.name for x in WATERS.values()))
        db = hub().db
        d = (db.get("dark") or {}).get(key)
        if fresh or d is None:
            d = hunt_water(db, key)
        out = []
        for h in d["hunts"]:
            big = sorted((x for x in h["hulls"] if x["status"] == "dark"), key=lambda x: -x["length_m"])[:6]
            e = self.add("observation", "dark_ships", f"{d['name']}: {h['text']}", time=h["time"], lat=d["lat"], lon=d["lon"], data=h["counts"])
            out.append({"evidence": e, "text": h["text"], "dark": [{k: round(x[k], 3) for k in ("lat", "lon", "length_m")} for x in big]})
        return {"water": d["name"], "why_watched": d["why"], "hunts": out, "followed": d["followed"][:5]}

    def t_blast_radar(self, where: str, date: str, radius_km: float | None = None) -> dict:
        from ..blast import detect_damage
        from ..geo import AOI
        from ..models import parse_dt
        from .cue import save_blast

        lat, lon, label, _ = self._spot(where)
        b = detect_damage(AOI.from_point(lat, lon, min(max(radius_km or 2.0, 0.5), 4), label), parse_dt(date))
        e = self.add("observation", "blast_radar", f"{label}, after {date}: {b.sentence()}", time=b.after[-1], lat=lat, lon=lon,
                     data={"damaged_ha": round(b.damaged_ha, 1), "share": round(b.share, 3), "seen": bool(b.seen)}, links={"after": f"/api/live/look/{save_blast(b)}/after"})  # fmt: skip
        return {"evidence": e, "text": b.sentence(), "places": b.blobs[:6]}

    def t_listen_for_blast(self, where: str, time: str, minutes: float | None = None) -> dict:
        from ..models import parse_dt
        from ..shockwave import listen

        lat, lon, label, r = self._spot(where)
        h = listen(lat, lon, parse_dt(time), min(max(minutes or 10, 1), 60), search_km=min(max(r, 60), 120))
        e = self.add("observation", "listen_for_blast", f"{label}: {h.sentence()}", time=h.time or time, lat=h.lat if h.found else lat, lon=h.lon if h.found else lon,
                     data={"found": h.found, "magnitude": h.magnitude, "limit": h.limit, "stations": len(h.heard_by)})  # fmt: skip
        return {"evidence": e, "text": h.sentence(), "listed": h.listed, "would_have_heard_above": h.limit, "through_the_air": h.air and h.air["heard"]}

    def t_heard_in_air(self, where: str, time: str, minutes_unsure: float | None = None) -> dict:
        from ..ear import confirm
        from ..models import parse_dt

        lat, lon, label, _ = self._spot(where)
        d = confirm(lat, lon, parse_dt(time), min(max(minutes_unsure or 3, 1), 45))
        n = sum(h["p"] < 0.05 for h in d["arrays"])
        t = f"{label}: " + (f"heard through the air by {n} of {len(d['arrays'])} microphone arrays, chance of luck {d['p']:.1%}" if d["heard"] else "not heard through the air above usual noise")
        return {"evidence": self.add("observation", "heard_in_air", t, time=time, lat=lat, lon=lon, data={"p": d["p"], "heard": d["heard"]}), "text": t, "arrays": d["arrays"], "caution": "Silence proves little: upper winds decide who hears."}

    def t_rocket_plume(self, pad: str, time: str) -> dict:
        from datetime import timedelta

        from .. import launch as L
        from ..models import parse_dt

        if pad not in L.PADS:
            return {"error": f"unknown pad; one of {', '.join(L.PADS)}"}
        at = parse_dt(time)
        got = [p for p in L.look(pad, at - timedelta(minutes=1), at + timedelta(minutes=9)) if L.believable(p)]
        name, lat, lon, _ = L.PADS[pad]
        t = f"{name}: " + (f"a rocket plume in {len(got)} weather satellite pictures, first at {got[0].t}" if got else "no plume seen; it may have fallen between two pictures")
        return {"evidence": self.add("observation", "rocket_plume", t, time=got[0].t if got else time, lat=lat, lon=lon, data={"pictures": len(got)}), "text": t, "plumes": [p.dict() for p in got[:6]]}

    def _sense(self, name: str) -> dict:
        from . import senses

        h = self._hub()
        d = senses.latest(h, name)
        return d if d.get("at") else senses.run(h, name)

    def t_orbit_watch(self) -> dict:
        d = self._sense("orbits")
        out = []
        for p in [p for p in d.get("pairs", []) if p["state"]][:8]:
            t = f"{p['a']} ({p['a_owner']}) is within {p['min_km']:.0f} km of {p['b']} ({p['b_owner']}) today"
            out.append({"evidence": self.add("observation", "orbit_watch", t, data={"km": p["min_km"], "speed_ms": p["speed_ms"]}), "text": t})
        return {"beside_others": out, "changing_slot": d.get("moving", [])[:10], "burns": d.get("burns", [])[:12], "caution": d.get("note", d.get("error", ""))}

    def t_radar_weather(self) -> dict:
        d = self._sense("radar")
        out = []
        for r in d.get("regions", []):
            if r["state"] in ("louder", "quieter"):
                t = f"{r['region']}: military-band radar noise {r['now']:.1%} against {r['usual']:.1%} usual ({r['state']}), to {r['readings'][-1]['z']}"
                out.append({"evidence": self.add("observation", "radar_weather", t, time=r["readings"][-1]["z"], lat=r["lat"], lon=r["lon"]), "text": t})
        rest = [{k: r.get(k) for k in ("region", "now", "usual", "state")} for r in d.get("regions", [])]
        return {"changed": out, "all": rest, "caution": "Weather radars and civil links count too. Region level only."}

    def t_learned_rules(self, topic: str | None = None) -> dict:
        from . import crucible

        b = crucible.board()
        ws = [w for w in (topic or "").lower().split() if len(w) > 3]
        rs = [r for r in b["rules"] if not ws or any(w in r["text"].lower() for w in ws)][:10]
        out = [{"evidence": self.add("reference", "learned_rules", f"{r['text']}: came true {r['came_true']} of {r['fired']} times, usual {r['usual_would_be']}"), "text": r["text"]} for r in rs]
        return {"rules": out, "next_week": b["next_week"][:6], "caution": b["note"]}

    def t_plant_heat(self, country: str) -> dict:
        from ..pulse import assess

        d = assess(country)
        out = []
        for r in [r for r in d["sites"] if r["state"] == "cold"][:10]:
            t = f"{r['name'] or 'Unnamed heat source'} ({r['place']}) last glowed {r['last_seen']}, after glowing on {r['usual_share']:.0%} of days"
            out.append({"evidence": self.add("observation", "plant_heat", t, time=r["last_seen"], lat=r["lat"], lon=r["lon"]), "text": t})
        return {"country": d["country"], "archive_until": d["until"], "counts": d["counts"], "cold": out, "note": d["note"]}

    def t_shipping_ripple(self, kind: str | None = None) -> dict:
        from .ripple import assess

        d = assess(kind or "all")
        out = []
        for r in d["off_normal"][:8]:
            t = f"{r['strait']}: {r['now']:.0f} ships a day against {r['usual']:.0f} usual ({r['change']:+.0%}), for {r['weeks']} weeks"
            out.append({"evidence": self.add("observation", "shipping_ripple", f"{t}, to {d['until']}", time=d["until"]), "text": t, "linked": r["linked"]})
        return {"until": d["until"], "kind": d["kind"], "off_normal": out, "links": d["links"][:12], "caution": "Links are past habits, not proof of cause."}

    def t_market_odds(self, topic: str | None = None) -> dict:
        from . import odds

        h = self._hub()
        if not h.db.get("odds"):
            odds.update(h)
        b = odds.board(h, 400)
        want = set(words(topic)) if topic else set()
        pool = {q["id"]: q for q in b["jumps"] + b["questions"]}.values()
        rows = [q for q in pool if want & set(words(f"{q['question']} {q['place']}"))] if want else b["jumps"] + b["questions"][:8]
        out = []
        for q in rows[:10]:
            t = f"{q['by']}: {q['question']} {q['p']:.0%}" + (f" ({q['day_move']:+.0%} since yesterday)" if abs(q["day_move"]) >= 0.02 else "")
            out.append({"evidence": self.add("reference", "market_odds", t, lat=q["lat"], lon=q["lon"], links={"market": q["url"]}), "text": t, "closes": q["ends"]})
        return {"questions": out, "caution": "Crowd opinion. Use it beside evidence, never as evidence that something happened."}

    def t_world_as_known(self, time: str, topic: str | None = None) -> dict:
        from ..models import parse_dt

        t = parse_dt(time).timestamp()
        box = self._hub().box
        rows = sorted(box.as_of(t, t - 48 * 3600, "situation"), key=lambda e: -e["data"]["severity"] * e["data"]["confidence"])
        if topic:
            want = set(words(topic))
            rows = [e for e in rows if want & set(words(f"{e['data']['title']} {e['data']['place']} {e['data']['country']}"))]
        out = []
        for e in rows[:8]:
            d = e["data"]
            s = f"Known by then: {d['title']} ({d['place']}), confidence {d['confidence']:.0%}"
            out.append({"evidence": self.add("observation", "world_as_known", s, time=time, lat=d["lat"], lon=d["lon"]), "text": s})
        return {"as_of": time, "situations": out, "record_starts_ms": box.head()["from_ms"]}
