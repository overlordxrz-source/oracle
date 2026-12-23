"""The agent's view of the live world: small, cheap tools that return cited evidence."""

from __future__ import annotations

import re
from datetime import datetime, timezone

from ..gazetteer import distance_km, gazetteer
from .db import days_ago
from .fusion import tokens as words

_NONE: dict = {}


def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


_S, _N = {"type": "string"}, {"type": "number"}
LIVE_TOOLS: list[dict] = [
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
        "vehicles and tanks on it. 5-60 s.",
        "input_schema": _schema({"where": _S}, ["where"]),
    },
]


class LiveTools:
    """Mixed into ``oracle.tools.Toolbox``."""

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

    def t_sharpest_look(self, where: str) -> dict:
        from .sharp import dossier

        aoi = self._aoi(where, None, 1, 5)
        lat, lon = aoi.center
        d = dossier(lat, lon)
        img = f"/api/live/look/{d['census']['id']}/after" if d.get("census") else ""
        e = self.add(
            "observation" if d.get("census") else "reference",
            "sharpest_look",
            d["text"],
            lat=lat,
            lon=lon,
            links={"image": img} if img else {},
            data={"counts": (d.get("census") or {}).get("counts", {})},
        )
        wb = d.get("wayback") or {}
        return {
            "evidence": e,
            "text": d["text"],
            "difference_from_earlier": d.get("difference"),
            "esri_view": {k: wb.get(k) for k in ("captured", "resolution", "sensor")},
            "scenes": [{k: s[k] for k in ("source", "gsd", "date")} for s in d["shots"][:6]],
        }
