"""Round 5: the live world. All offline: made-up signals, synthetic images, a mock LLM server."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from oracle.live import fusion, movers, verify, watch
from oracle.live import text as T
from oracle.live.db import LiveDB
from oracle.live.hub import Hub
from oracle.live.model import Signal, now


def sig(title, lat=34.5, lon=69.2, source="news", layer="conflict", outlet="a.com", mins=30, sev=0.7, **kw):
    t = now() - timedelta(minutes=mins)
    a = {"outlet": outlet, "domain": outlet, **kw.pop("attrs", {})}
    return Signal(
        f"{title}|{outlet}"[:60], source, layer, t, lat, lon, title, sev, 0.8, 10, url=f"https://{outlet}/x", attrs=a, **kw
    )


@pytest.fixture()
def hub(tmp_path):
    h = Hub(LiveDB(tmp_path / "live.db"), cue=False)
    yield h
    h.stop()


# ------------------------------------------------------------------ reading headlines


@pytest.mark.parametrize(
    ("title", "layer"),
    [
        ("Air strike kills 12 in border village", "conflict"),
        ("Two tankers attacked near Strait of Hormuz", "maritime"),
        ("Magnitude 7.1 earthquake strikes off Japan", None),
        ("Film review: a war story that explodes on screen", None),
        ("Stock market crash wipes out gains", None),
        ("Porch pirate caught swiping packages, police say", None),
    ],
)
def test_headlines_are_sorted_into_layers(title, layer):
    got = T.classify(title)
    if layer is None:
        assert got is None or got[0] != "conflict"
    else:
        assert got and got[0] == layer


def test_talk_about_an_event_ranks_below_the_event():
    assert T.classify("President touts naval blockade near Hormuz")[1] < T.classify("Two LNG tankers attacked near Hormuz")[1]


# ------------------------------------------------------------------ fusion


def test_reports_of_one_event_become_one_situation_and_more_outlets_mean_more_confidence():
    one = fusion.fuse([sig("Air strike kills 12 civilians near Kabul", outlet="a.com")])
    many = fusion.fuse(
        [
            sig("Air strike kills 12 civilians near Kabul", outlet="a.com"),
            sig("Kabul air strike kills 12 civilians, officials say", outlet="b.org"),
            sig("12 civilians killed in Kabul air strike", outlet="c.net"),
            sig("Ferry sinks off Java, dozens missing", -6.5, 110, layer="maritime", outlet="d.com"),
        ]
    )
    assert len(one) == 1
    kabul = [s for s in many if "Kabul" in s.title]
    assert len(many) == 2 and len(kabul) == 1
    assert kabul[0].confidence > one[0].confidence
    assert len(kabul[0].reports) == 3


def test_a_situation_keeps_its_id_while_it_grows():
    a = [sig("Air strike kills 12 civilians near Kabul", outlet="a.com")]
    first = fusion.fuse(a)
    b = [*a, sig("Kabul air strike kills 14 civilians", outlet="b.org", mins=5)]
    later = fusion.stabilise(fusion.fuse(b), {s.id: set(s.members) for s in first})
    assert later[0].id == first[0].id


# ------------------------------------------------------------------ aircraft


def test_orbits_are_told_from_flights():
    t0 = time.time() - 3600
    circle = [(t0 + i * 60, 45 + 0.4 * np.sin(i / 3), 30 + 0.5 * np.cos(i / 3)) for i in range(50)]
    straight = [(t0 + i * 60, 45.0, 20 + 0.15 * i) for i in range(50)]
    o = movers.orbiting(circle)
    assert o and abs(o["lat"] - 45) < 0.1 and 25 < o["radius_km"] < 60
    assert movers.orbiting(straight) is None


def test_a_plane_with_no_trail_yet_does_not_break_the_picture(hub):
    hub.air.update(
        [{"id": "abc", "call": "X1", "type": "RC135", "role": "recon", "desc": "", "lat": 50.0, "lon": 30.0, "t": time.time()}]
    )
    hub.ingest([sig("Air strike kills 12 civilians near Kabul")])
    hub.fuse()
    assert hub.orbits == [] and len(hub.situations) == 1


# ------------------------------------------------------------------ watch zones


def test_zones_alert_once_and_only_on_news(hub):
    hub.ingest([sig("Air strike kills 12 civilians near Kabul")])
    hub.fuse()
    z = watch.add(hub, 34.5, 69.2, 80, "Kabul")
    hub.fuse()
    assert watch.alerts(hub) == []  # already there when the zone was drawn
    hub.ingest([sig("Protesters storm parliament building", 34.6, 69.3, layer="unrest", outlet="z.org", mins=2)])
    hub.ingest([sig("Protesters storm assembly hall", 10.0, 10.0, layer="unrest", outlet="y.org", mins=2)])
    hub.fuse()
    hub.fuse()
    al = watch.alerts(hub)
    assert [a["kind"] for a in al] == ["situation"] and "parliament" in al[0]["text"]
    assert watch.remove(hub, z["id"]) and watch.alerts(hub) == [] and not watch.remove(hub, z["id"])


# ------------------------------------------------------------------ the satellite verdict


def _bands(rng, burnt=None, haze=0.0, n=120):
    base = {"blue": 0.06, "green": 0.09, "red": 0.08, "nir": 0.34, "swir16": 0.2, "swir22": 0.12}
    b = {k: np.full((n, n), v, np.float32) + rng.normal(0, 0.006, (n, n)).astype(np.float32) + haze for k, v in base.items()}
    if burnt:
        r = slice(*burnt)
        b["nir"][r, r], b["swir22"][r, r], b["swir16"][r, r] = 0.1, 0.2, 0.19
    return b, np.ones((n, n), bool)


def _judge(monkeypatch, after, before, layer="fire", last_year=()):
    from oracle.geo import AOI

    ev = datetime(2026, 6, 1, tzinfo=timezone.utc)
    mk = lambda i, t: SimpleNamespace(id=f"s{i}", datetime=t, cloud_cover=5, date=t.date().isoformat())  # noqa: E731
    a = [mk(f"a{i}", ev + timedelta(days=2 + 3 * i)) for i in range(len(after))]
    b = [mk(f"b{i}", ev - timedelta(days=3 + 5 * i)) for i in range(len(before))]
    data = {s.id: d for s, d in zip([*a, *b], [*after, *before], strict=True)}
    monkeypatch.setattr(verify, "scenes", lambda *_a, **_k: (a, b))
    y = [mk(f"y{i}", ev - timedelta(days=365)) for i in range(len(last_year))]
    data.update({s.id: d for s, d in zip(y, last_year, strict=True)})
    monkeypatch.setattr(verify, "last_seasons", lambda *_a, **_k: y)
    monkeypatch.setattr(verify, "_read_s2", lambda s, grid: data[s.id])
    aoi = AOI.from_point(10.0, 10.0, 0.6)
    monkeypatch.setattr(verify, "Grid", SimpleNamespace(for_aoi=lambda *_a, **_k: SimpleNamespace(res=10.0, crs="EPSG:32632", transform=__import__("rasterio").transform.from_origin(5e5, 1.1e6, 10, 10), bounds=(0, 0, 1, 1), width=120, height=120)))  # fmt: skip
    return verify.verify(aoi, layer, ev, ev + timedelta(days=10))


def test_a_burn_that_stays_is_confirmed(monkeypatch):
    rng = np.random.default_rng(1)
    v = _judge(monkeypatch, [_bands(rng, (30, 60)), _bands(rng, (30, 60))], [_bands(rng) for _ in range(6)])
    f = v.seen[0]
    assert f.kind == "burn" and f.persists and 6 < f.area_ha < 12 and max(f.controls_ha) == 0


def test_a_change_that_is_gone_next_time_is_not_reported(monkeypatch):
    rng = np.random.default_rng(2)
    v = _judge(monkeypatch, [_bands(rng, (30, 60)), _bands(rng)], [_bands(rng) for _ in range(6)])
    assert not v.seen and v.findings[0].persists is False


def test_a_place_that_always_changes_like_this_proves_nothing(monkeypatch):
    rng = np.random.default_rng(3)
    past = [_bands(rng, (70, 105)) if i == 2 else _bands(rng) for i in range(6)]
    v = _judge(monkeypatch, [_bands(rng, (30, 60))], past)
    assert not v.seen and max(v.findings[0].controls_ha) > 5


def test_what_happens_every_year_is_the_season_not_the_event(monkeypatch):
    rng = np.random.default_rng(4)
    two, six = [_bands(rng, (30, 60)), _bands(rng, (30, 60))], [_bands(rng) for _ in range(6)]
    v = _judge(monkeypatch, two, six, last_year=[_bands(rng, (28, 62))])
    assert not v.seen and v.findings[0].seasonal_ha > 5
    from oracle.live.cue import _verdict

    v.after.datetime = datetime(2026, 6, 3, tzinfo=timezone.utc)
    assert _verdict(v)[0] == "nothing" and "the season, not the event" in _verdict(v)[1]
    v = _judge(monkeypatch, two, six, last_year=[_bands(rng)])
    assert v.seen and v.findings[0].seasonal_ha == 0
    assert _verdict(v)[0] == "confirmed" and "isn't there at this time of year" in _verdict(v)[1]


# ------------------------------------------------------------------ free LLMs


class FakeGroq(BaseHTTPRequestHandler):
    """Groq's free tier in small: 8,000 tokens per model per (short) minute, 413, 429, 404."""

    LIMIT, WINDOW = 8000, 1.5
    used: dict = {}
    log: list = []
    turns = 0

    def do_POST(self):
        c = type(self)
        raw = self.rfile.read(int(self.headers["content-length"]))
        b = json.loads(raw)
        size = int(len(raw) / 3.6) + b["max_tokens"]
        m, t = b["model"], time.time()
        c.log.append((m, size, bool(b.get("tools"))))
        if m == "gone":
            return self.reply(404, {"error": {"message": "The model `gone` does not exist"}})
        if size > c.LIMIT:
            return self.reply(413, {"error": {"message": "Request too large for model"}})
        spent = sum(n for at, n in c.used.get(m, []) if t - at < c.WINDOW)
        if spent + size > c.LIMIT:
            return self.reply(429, {"error": {"message": "Rate limit reached. Please try again in 1.2s"}}, {"retry-after": "1"})
        c.used.setdefault(m, []).append((t, size))
        c.turns += 1
        if b.get("tools") and c.turns < 3:
            args = json.dumps({"where": "Kabul"} if c.turns == 1 else {"topic": "conflict"})
            msg = {
                "content": "",
                "tool_calls": [{"id": f"c{c.turns}", "type": "function", "function": {"name": "world_now", "arguments": args}}],
            }
        else:
            msg = {
                "content": "<think>secret</think>**Bottom line**\n- An air strike near Kabul is widely reported [E1].\n- Aliens landed [E999]."
            }
        return self.reply(200, {"choices": [{"message": msg}], "usage": {}})

    def reply(self, code, d, headers=None):
        x = json.dumps(d).encode()
        self.send_response(code)
        for k, v in {"content-type": "application/json", "content-length": str(len(x)), **(headers or {})}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(x)

    def log_message(self, *_):
        pass


@pytest.fixture()
def groq():
    h = type("H", (FakeGroq,), {"used": {}, "log": [], "turns": 0})
    srv = HTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield h, f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_agent_answers_within_the_free_tier(groq, hub, monkeypatch):
    from oracle import agent, llm

    h, base = groq
    for i in range(12):
        hub.ingest(
            [
                sig(
                    f"Air strike number {i} kills {i + 3} near Kabul, ministry says " + "in a long headline " * 6,
                    outlet=f"o{i}.com",
                )
            ]
        )
    hub.fuse()
    monkeypatch.setattr("oracle.live.hub.ready_hub", lambda *a, **k: hub)
    monkeypatch.setattr(llm, "providers", lambda: [llm.Provider("groq", base, "k", ["gone", "a", "b"])])
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ORACLE_LLM", "")
    inv = agent.investigate("What is happening in Kabul right now?", use_llm=None)
    assert inv.status == "done", inv.error
    assert inv.engine.startswith("groq:"), (inv.engine, [s.get("summary") for s in inv.steps])
    assert "air strike" in inv.answer.lower() and "secret" not in inv.answer
    assert all(size <= 8000 for _, size, _ in h.log)  # never even tried a request that cannot fit
    assert "E999" in json.dumps(inv.provenance["unknown"])  # an invented citation is called out


def test_rate_limits_rotate_then_wait(groq):
    from oracle import llm

    h, base = groq
    p = llm.Provider("groq", base, "k", ["a", "b"])
    big = [{"role": "user", "content": "x" * 14000}]
    used = [p.chat(big).model for _ in range(3)]
    assert used[:2] == ["a", "b"] and used[2] in ("a", "b")


def test_retry_after_reads_groqs_wording():
    from oracle import llm

    r = SimpleNamespace(headers={})
    assert 67 < llm.retry_after(r, "Please try again in 1m7.66s.") < 69
    assert llm.retry_after(r, "try again in 340ms") < 1
    assert llm.retry_after(SimpleNamespace(headers={"retry-after": "7"})) == 7


# ------------------------------------------------------------------ the API and the sky


def test_live_api(hub, monkeypatch):
    from fastapi.testclient import TestClient

    from oracle.live import api
    from oracle.server import app

    monkeypatch.setattr(api, "hub", lambda: hub)
    hub.ingest([sig("Air strike kills 12 civilians near Kabul")])
    s = hub.fuse()[0]
    c = TestClient(app)
    assert c.get("/api/live/world").json()["situations"][0]["id"] == s.id
    assert c.get(f"/api/live/situation/{s.id}").json()["title"] == s.title
    assert c.get("/api/live/situation/nope").status_code == 404
    z = c.post("/api/live/zones", json={"lat": 34.5, "lon": 69.2, "radius_km": 50, "name": "K"}).json()
    assert c.get("/api/live/zones").json()["zones"][0]["name"] == "K"
    assert c.delete(f"/api/live/zones/{z['id']}").json() == {"ok": True}
    assert c.post("/api/live/zones", json={"lat": 134, "lon": 0, "radius_km": 50}).status_code == 422
    assert c.get("/api/live/look/..%2f..%2fsecret/after").status_code == 404
    assert "live.js" in c.get("/").text and c.get("/static/live.js").status_code == 200


def test_satellites_move_like_satellites(monkeypatch):
    from oracle import passes

    tle = (
        "1 40697U 15028A   26001.50000000  .00000100  00000-0  50000-4 0  9990",
        "2 40697  98.5690  77.0000 0001000  90.0000 270.0000 14.30820000500009",
    )
    monkeypatch.setattr(passes, "_fetch_tles", lambda: {"SENTINEL-2A": tle})
    g = passes.ground_tracks(minutes=101, start=datetime(2026, 1, 1, 12, tzinfo=timezone.utc))
    s = g["satellites"][0]
    lats = [p[1] for p in s["path"]]
    assert 760 < s["alt_km"] < 830 and max(lats) > 80 and min(lats) < -80  # one polar orbit in ~100 min


def test_wayback_walk_finds_every_capture_and_remembers(tmp_path, monkeypatch):
    from oracle.sources import wayback as w

    rels = [
        {"release": 100 - i, "date": f"20{25 - i // 4:02d}-01-01", "title": "", "tiles": "", "metadata": str(100 - i)}
        for i in range(40)
    ]
    owner = lambda rel: 61 + (rel - 61) // 10 * 10  # each capture is re-served by ten releases  # noqa: E731
    calls = []

    class C:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def get(self, url, **_):
            rel = int(url.split("/tilemap/")[1].split("/")[0])
            calls.append(rel)
            return SimpleNamespace(status_code=200, json=lambda: {"data": [1], "select": [owner(rel)]})

    monkeypatch.setattr(w, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(w, "releases", lambda: rels)
    monkeypatch.setattr(w, "client", C)
    monkeypatch.setattr(
        w,
        "_metadata",
        lambda c, url, la, lo: {**w.NO_META, "captured": f"2020-01-{int(url) - 60:02d}", "resolution": 0.3, "sensor": "x"},
    )
    got = w.versions(1.0, 2.0)
    assert [v["release"] for v in got] == [91, 81, 71, 61]
    n = len(calls)
    assert [v["captured"] for v in w.versions(1.0, 2.0)] == [v["captured"] for v in got] and len(calls) == n


def test_brief_uses_the_free_model_and_says_so(groq, tmp_path, monkeypatch):
    from oracle import brief, llm
    from oracle.store import Store

    _, base = groq
    monkeypatch.setenv("ORACLE_LLM_PROVIDER", "groq")
    monkeypatch.setattr(llm, "providers", lambda: [llm.Provider("groq", base, "k", ["a"])])
    md, engine = brief.brief(Store(tmp_path / "o.db"), use_llm=True)
    assert engine == "groq" and "Kabul" in md and "secret" not in md
    monkeypatch.setattr(llm, "providers", list)
    assert brief.brief(Store(tmp_path / "o.db"))[1] == "template"
