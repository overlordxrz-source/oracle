"""The hub: runs every feed on its own clock, remembers, fuses, and hands out the picture.

One process, a few threads, no broker. Each feed backs off on its own when its source is
down, so a dead API costs one grey dot on the status line and nothing else.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..gazetteer import distance_km, near
from ..http import log
from . import feeds, fleet, fusion, movers, skeptic, watch, waters
from .blackbox import BlackBox
from .db import LiveDB, days_ago
from .model import LAYERS, Signal, now


@dataclass
class Feed:
    name: str
    every_s: float
    run: Callable[[], int | None]  # returns how many items it brought
    label: str = ""
    ok: float = 0.0  # last success
    tried: float = 0.0
    fails: int = 0
    error: str = ""
    n: int = 0
    busy: bool = False
    optional: bool = False  # its absence is normal (blocked networks, no key)

    def due(self, t: float) -> bool:
        wait = self.every_s if not self.fails else min(self.every_s * 2 ** min(self.fails, 6), max(self.every_s, 1800))
        return not self.busy and t - self.tried >= wait

    def status(self) -> dict:
        t = time.time()
        state = (
            "wait"
            if not self.tried
            else "down"
            if self.fails >= 2 or not self.ok
            else "late"
            if t - self.ok > 3 * self.every_s + 60
            else "ok"
        )
        return {
            "name": self.name,
            "label": self.label or self.name,
            "state": state,
            "items": self.n,
            "age_s": round(t - self.ok) if self.ok else None,
            "error": self.error if self.fails else "",
            "optional": self.optional,
        }


class Hub:
    def __init__(self, db: LiveDB | None = None, cue: bool | None = None) -> None:
        self.db = db or LiveDB()
        self.box = BlackBox(os.environ.get("ORACLE_BLACKBOX") or Path(self.db.path).with_name("blackbox.db"))
        self.signals: dict[str, Signal] = {}
        self.situations: list[fusion.Situation] = []
        self.sit_at: float = 0.0
        self.baseline = fusion.Baseline()
        self.air = movers.Movers(ttl_s=600)
        self.sea = movers.Movers(ttl_s=3600)
        self.sky: list[dict] = []
        self.squawks: list[dict] = []
        self.ships: list[dict] = []  # fleet tracker
        self.orbits: list[dict] = []  # aircraft holding a pattern
        self.jam: dict = {"date": None, "cells": []}
        self.lock = threading.RLock()
        self._shift_lock = threading.Lock()
        self.dirty = threading.Event()
        self.stop_ev = threading.Event()
        self.threads: list[threading.Thread] = []
        self.pool = ThreadPoolExecutor(8, thread_name_prefix="feed")
        self.started = 0.0
        self.cue_on = cue if cue is not None else os.environ.get("ORACLE_AUTOCUE", "1") not in ("0", "off", "no")
        self.cueing: str | None = None
        self._base_day: object = None
        self._frame_t = {"movers": 0.0, "situations": 0.0, "ais": 0.0}
        self.shift: str | None = None  # what the night analyst is doing
        s = self._sig
        self.feeds = [
            Feed("news", 300, s(feeds.news), "Newsrooms (14)"),
            Feed("gdelt", 900, self._gdelt, "GDELT world news"),
            Feed("firms", 1800, self._firms, "VIIRS heat from orbit"),
            Feed("mil", 20, self._mil, "Military aircraft"),
            Feed("ais", 60, self._ais, "Ships, Baltic"),
            Feed("usgs", 120, s(feeds.usgs), "Earthquakes"),
            Feed("gdacs", 600, s(feeds.gdacs), "Disaster alerts"),
            Feed("eonet", 1800, s(feeds.eonet), "Storms & volcanoes"),
            Feed("ioda", 600, s(feeds.ioda), "Internet outages"),
            Feed("gpsjam", 7200, self._jam, "GPS interference"),
            Feed("fleet", 7200, self._fleet, "US Navy fleet tracker"),
            Feed("launches", 3600, s(feeds.launches), "Rocket launches"),
            Feed("swpc", 900, s(feeds.swpc), "Space weather"),
            Feed("squawk", 90, self._squawk, "Aircraft emergencies"),
            Feed("odds", 1800, self._odds, "Prediction markets", optional=True),
            Feed("sky", 900, self._sky, "All air traffic", optional=True),
        ]
        if os.environ.get("AISSTREAM_API_KEY"):
            self.feeds.append(Feed("aisstream", 1e9, lambda: None, "Ships, worldwide", optional=True))

    # ------------------------------------------------------------------ feeds

    def _sig(self, fn: Callable[[], list[Signal]]) -> Callable[[], int]:
        def run() -> int:
            return self.ingest(fn())

        return run

    def ingest(self, sigs: list[Signal]) -> int:
        if sigs:
            changed = self.db.add(sigs)
            self._seal(lambda: self.box.add_signals(sigs))
            with self.lock:
                for x in sigs:
                    self.signals[x.id] = x
            if changed:
                self.dirty.set()
        return len(sigs)

    def _seal(self, write: Callable[[], object]) -> None:
        """Write to the black box; a full disk there must not blind the live picture."""
        try:
            write()
        except Exception as exc:  # noqa: BLE001
            log(f"  black box: {type(exc).__name__}: {exc}")

    def _odds(self) -> int:
        from . import odds

        return odds.update(self)

    def _gdelt(self) -> int:
        # First run (or after a break): fill in what was missed, up to two days.
        last = self.db.get("gdelt_last", 0)
        gap = int(min((time.time() - last) // 900 + 1, 192))
        got = feeds.gdelt(back=gap)
        self.db.put("gdelt_last", time.time())
        return self.ingest(got)

    def _history(self, days: int = 9) -> None:
        """Once: read the last days of GDELT, so "unusual for this place" means something."""
        self.stop_ev.wait(20)
        for d in range(self.db.get("gdelt_back", 2), days):
            if self.stop_ev.is_set():
                return
            try:
                self.db.add(feeds.gdelt(back=96, skip=96 * d))
                self.db.put("gdelt_back", d + 1)
            except Exception as exc:  # noqa: BLE001
                log(f"  history: {type(exc).__name__}: {exc}")
                return
            self._base_day = None  # refit with the longer memory
            self.stop_ev.wait(3)
        self.dirty.set()

    def _firms(self) -> int:
        if not feeds.HEAT.days:
            for d, cells in (self.db.get("heat_days") or {}).items():
                feeds.HEAT.days[d] = set(cells)
        n = self.ingest(feeds.firms())
        self.db.put("heat_days", {d: sorted(c) for d, c in feeds.HEAT.days.items()})
        self.dirty.set()
        return len(feeds.HEAT.pts) or n

    def _mil(self) -> int:
        self.air.update(movers.military())
        return len(self.air)

    def _ais(self) -> int:
        rows = movers.digitraffic()
        self.sea.update(rows)
        return len(rows)

    def _jam(self) -> int:
        sigs = feeds.gpsjam()
        self.jam = {"date": feeds.JAM["date"], "cells": feeds.JAM["cells"]}
        self.ingest(sigs)
        return len(self.jam["cells"])

    def _fleet(self) -> int:
        reps = fleet.reports()
        old = {r["url"]: r for r in self.db.get("fleet_reports") or []}
        old.update({r["url"]: r for r in reps})
        reps = sorted(old.values(), key=lambda r: r["date"], reverse=True)[:60]
        self.db.put("fleet_reports", reps)
        self.ships = fleet.current(reps)
        self.ingest(fleet.signals(self.ships))
        return len(self.ships)

    def _sky(self) -> int:
        self.sky = movers.opensky()
        return len(self.sky)

    def _squawk(self) -> int:
        self.squawks = movers.emergencies()
        return len(self.squawks)

    # ------------------------------------------------------------------ fusion

    def fuse(self) -> list[fusion.Situation]:
        today = now().date()
        if self._base_day != today or self.baseline.days < 1:
            past = [s for s in self.db.signals(days_ago(30), days_ago(1)) if s.source in fusion.REPORTS]
            first = min((s.time for s in past), default=None)
            self.baseline.fit(past, (now() - first).total_seconds() / 86400 - 1 if first else 0)
            self._base_day = today
        with self.lock:
            cut = now() - timedelta(hours=fusion.WINDOW_H + 12)
            self.signals = {k: v for k, v in self.signals.items() if v.time > cut or v.layer in ("naval", "volcano")}
            sigs = list(self.signals.values())
            old = {s.id: set(s.members) for s in self.situations}
            looks = {s.id: s.imagery for s in self.situations if s.imagery}
        new = fusion.fuse(sigs, self.baseline, feeds.HEAT, self.air.snapshot(), self.jam["cells"])
        new = fusion.stabilise(new, old)
        for s in new:
            s.imagery = looks.get(s.id) or next(iter(self.db.looks(s.id)), None)
        for s in new[:150]:
            s.doubt = skeptic.attack(s, self)
            s.score *= 1 - 0.5 * s.doubt["doubt"]  # what falls apart under questioning sinks in the list
        new.sort(key=lambda s: -s.score)
        with self.lock:
            self.situations, self.sit_at = new, time.time()
        self._seal(lambda: self.box.add((f"situation:{s.id}", f"situation.{s.layer}", "fusion", s.last.timestamp(), sealed(s)) for s in new[:60]))
        try:
            self.orbits = self._orbits()
            watch.check(self)
        except Exception as exc:  # noqa: BLE001 - extras must not take the picture down
            log(f"  orbits/zones failed: {type(exc).__name__}: {exc}")
        return new

    def _orbits(self) -> list[dict]:
        """Aircraft holding a pattern, and the situation each one is closest to."""
        out = []
        for a, trail in self.air.trails():
            if a["role"] in ("trainer", "other") or a.get("ground"):
                continue
            o = movers.orbiting(trail)
            if not o:
                continue
            near_by = [
                (distance_km(o["lat"], o["lon"], s.lat, s.lon), s)
                for s in self.situations[:120]
                if s.layer in ("conflict", "naval", "maritime", "unrest", "jamming")
            ]
            km, s = min(near_by, key=lambda x: x[0], default=(9e9, None))
            out.append(
                {
                    **o,
                    **{k: a[k] for k in ("id", "call", "type", "role", "desc")},
                    "place": near(o["lat"], o["lon"])[0],
                    "situation": {"id": s.id, "title": s.title, "km": round(km)} if s and km < 600 else None,
                }
            )
        return out

    def situation(self, sid: str) -> fusion.Situation | None:
        with self.lock:
            return next((s for s in self.situations if s.id == sid), None)

    def attach(self, sid: str, look: dict) -> None:
        self.db.save_look(look.get("key") or f"{sid}:{time.time():.0f}", sid, look)
        s = self.situation(sid)
        if s:
            s.imagery = look

    # ------------------------------------------------------------------ life

    def start(self) -> Hub:
        if self.started:
            return self
        self.started = time.time()
        with self.lock:  # pick up where the last run stopped, so the first screen is never empty
            for x in self.db.signals(days_ago(3)):
                self.signals[x.id] = x
        self.ships = fleet.current(self.db.get("fleet_reports") or [])
        targets = [self._schedule, self._think, self._history]
        if self.cue_on:
            targets += [self._look, self._watch, self._sense]
        for f in targets:
            t = threading.Thread(target=f, name=f.__name__.strip("_"), daemon=True)
            t.start()
            self.threads.append(t)
        key = os.environ.get("AISSTREAM_API_KEY")
        if key:
            f = next(f for f in self.feeds if f.name == "aisstream")

            def sink(rows: list[dict], error: str = "") -> None:
                f.tried = time.time()
                if error:
                    f.fails, f.error = f.fails + 1, error
                    return
                self.sea.update(rows)
                f.ok, f.fails, f.n = time.time(), 0, len(self.sea)

            t = threading.Thread(target=movers.aisstream, args=(key, sink, self.stop_ev), name="aisstream", daemon=True)
            t.start()
            self.threads.append(t)
        return self

    def stop(self) -> None:
        self.stop_ev.set()
        self.dirty.set()
        for t in self.threads:
            t.join(timeout=2)
        self.pool.shutdown(wait=False, cancel_futures=True)

    def run_feed(self, f: Feed) -> None:
        f.busy, f.tried = True, time.time()
        try:
            n = f.run()
            f.ok, f.fails, f.error, f.n = time.time(), 0, "", int(n or 0)
        except Exception as exc:  # noqa: BLE001 - a dead source must never take the hub with it
            f.fails += 1
            f.error = f"{type(exc).__name__}: {str(exc)[:160]}"
            if f.fails == 1 and not f.optional:
                log(f"  live feed {f.name}: {f.error}")
        finally:
            f.busy = False

    def _schedule(self) -> None:
        while not self.stop_ev.is_set():
            t = time.time()
            for f in self.feeds:
                if f.name != "aisstream" and f.due(t):
                    f.busy = True
                    f.tried = t
                    self.pool.submit(self.run_feed, f)
            if t - self._frame_t["ais"] > waters.RECORD_EVERY and len(self.sea):
                self._frame_t["ais"] = t
                waters.record(self.db, self.sea.snapshot(), t)
            if t - self._frame_t["movers"] > 60 and len(self.air):
                self._frame_t["movers"] = t
                rows = [
                    [
                        a["id"],
                        a["call"],
                        a["type"],
                        a["role"],
                        round(a["lat"], 3),
                        round(a["lon"], 3),
                        a["track"],
                        a["kt"],
                        a["alt_ft"],
                    ]
                    for a in self.air.snapshot()
                ]
                self.db.frame("movers", rows, t)
            self.stop_ev.wait(1.0)

    def _think(self) -> None:
        self.stop_ev.wait(4)  # let the first quick feeds land
        last_prune = 0.0
        while not self.stop_ev.is_set():
            self.dirty.wait(timeout=120)
            self.dirty.clear()
            if self.stop_ev.is_set():
                return
            try:
                self.fuse()
                t = time.time()
                if t - self._frame_t["situations"] > 900 and self.situations:
                    self._frame_t["situations"] = t
                    self.db.frame("situations", [brief(s) for s in self.situations[:80]], t)
                if t - last_prune > 6 * 3600:
                    last_prune = t
                    self.db.prune()
            except Exception as exc:  # noqa: BLE001
                log(f"  fusion failed: {type(exc).__name__}: {exc}")
            self.stop_ev.wait(5)

    def _watch(self) -> None:
        """The slow jobs, one at a time: tripwire history, dark ship hunts, the night shift."""
        from . import night, ripple, tripwire

        self.stop_ev.wait(90)
        trip_at = 0.0
        while not self.stop_ev.is_set():
            try:
                if time.time() - trip_at > 6 * 3600:
                    trip_at = time.time()
                    tripwire.refresh()
                    self._seal(lambda: self.box.add(tripwire.to_seal(tripwire.assess())))
                    self._seal(lambda: self.box.add(ripple.to_seal()))
                key = waters.due(self.db)
                if key:
                    waters.hunt_water(self.db, key)
                if night.due(self.db):
                    self.run_shift()
            except Exception as exc:  # noqa: BLE001 - a failed job is retried on the next round
                log(f"  background job failed: {type(exc).__name__}: {exc}")
            self.stop_ev.wait(300)

    def _sense(self) -> None:
        """Orbits, radar noise, rocket plumes and the rule loop, each on its own clock."""
        from . import senses

        self.stop_ev.wait(150)
        while not self.stop_ev.is_set():
            for name in senses.due(self):
                if self.stop_ev.is_set():
                    return
                senses.run(self, name)
            self.stop_ev.wait(60)

    def run_shift(self) -> dict:
        from . import night

        with self._shift_lock:
            self.shift = "starting"
            try:
                return night.shift(self, progress=lambda s: setattr(self, "shift", s))
            finally:
                self.shift = None

    def _look(self) -> None:
        """Point satellites at the top situations, one at a time, unasked."""
        from . import cue

        self.stop_ev.wait(25)
        while not self.stop_ev.is_set():
            s = cue.next_target(self)
            if s is None:
                self.stop_ev.wait(60)
                continue
            self.cueing = s.id
            try:
                look = cue.look(s)
            except Exception as exc:  # noqa: BLE001
                look = cue.failed(s, exc)
            self.attach(s.id, look)
            if not (s.imagery or {}).get("sharp"):
                try:
                    look["sharp"] = cue.sharpen(s, look)
                    self.attach(s.id, look)
                except Exception as exc:  # noqa: BLE001 - extra, never essential
                    log(f"  sharp look failed: {type(exc).__name__}: {exc}")
            self.cueing = None
            self.stop_ev.wait(5)

    # ------------------------------------------------------------------ the picture

    def world(self, limit: int = 60) -> dict:
        with self.lock:
            sits = [s.to_dict() for s in self.situations[:limit]]
            n = len(self.situations)
        for s in sits:
            s["n_reports"], s["reports"] = len(s["reports"]), s["reports"][:4]
            s.pop("members")
        return {
            "time": now().isoformat(timespec="seconds"),
            "fused_at": datetime.fromtimestamp(self.sit_at, timezone.utc).isoformat(timespec="seconds") if self.sit_at else None,
            "situations": sits,
            "n_situations": n,
            "counts": {
                "signals": len(self.signals),
                "aircraft": len(self.air),
                "ships": len(self.sea),
                "sky": len(self.sky),
                "heat": len(feeds.HEAT.pts),
                "jam": len(self.jam["cells"]),
                "fleet": len(self.ships),
            },
            "feeds": [f.status() for f in self.feeds],
            "space": feeds.SPACE,
            "orbits": self.orbits,
            "alerts": watch.alerts(self)[:40],
            "cueing": self.cueing,
            "shift": self.shift,
            "baseline_days": round(self.baseline.days, 1),
            "learning": self.baseline.days < 3,
        }

    def once(self, names: list[str] | None = None, timeout: float = 75) -> Hub:
        """Run the feeds one time and fuse (for the CLI and the agent without a server)."""
        with self.lock:
            for x in self.db.signals(days_ago(3)):
                self.signals[x.id] = x
        todo = [f for f in self.feeds if (names is None or f.name in names) and f.name not in ("aisstream", "sky")]
        futs = [self.pool.submit(self.run_feed, f) for f in todo]
        end = time.time() + timeout
        for x in futs:
            try:
                x.result(timeout=max(end - time.time(), 0.1))
            except TimeoutError:
                pass
        self.fuse()
        return self


def sealed(s: fusion.Situation) -> dict:
    """What goes in the black box: coarse numbers, so only a real change makes a new entry."""
    return {"title": s.title, "layer": s.layer, "lat": round(s.lat, 2), "lon": round(s.lon, 2), "place": s.place, "country": s.country,
            "first": s.first.isoformat(timespec="minutes"), "severity": round(s.severity, 1), "confidence": round(s.confidence, 1),
            "outlets": s.outlets, "sensors": len(s.sensors), "toll": s.toll, "doubt": (s.doubt or {}).get("verdict", "")}  # fmt: skip


def brief(s: fusion.Situation) -> dict:
    return {
        "id": s.id, "layer": s.layer, "label": LAYERS.get(s.layer, (s.layer,))[0], "title": s.title, "lat": round(s.lat, 3), "lon": round(s.lon, 3),
        "place": s.place, "score": round(s.score, 3), "confidence": round(s.confidence, 2), "surprise": round(s.surprise, 2), "severity": round(s.severity, 2),
        "outlets": s.outlets, "why": s.why, "last": s.last.isoformat(timespec="minutes"), "first": s.first.isoformat(timespec="minutes"),
        "radius_km": round(s.radius_km), "doubt": (s.doubt or {}).get("verdict", ""),
    }  # fmt: skip


_HUB: Hub | None = None
_HUB_LOCK = threading.Lock()


def hub() -> Hub:
    """The process-wide hub (not started; the server or CLI decides that)."""
    global _HUB
    with _HUB_LOCK:
        if _HUB is None:
            _HUB = Hub()
        return _HUB


def ready_hub() -> Hub:
    """A hub with something in it: the running one, or a one-off collection."""
    h = hub()
    if h.started:
        for _ in range(60):  # first seconds after launch
            if h.situations:
                break
            time.sleep(0.5)
    elif not h.situations or time.time() - h.sit_at > 600:
        h.once()
    return h
