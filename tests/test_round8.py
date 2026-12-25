"""Launch Watch, Orbit Watch, Radar Weather, the second ear, the Skeptic and the rule loop. No network."""

import math
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from oracle import ear, launch, orbit
from oracle import radarweather as rw
from oracle.live import crucible, cue, fusion, senses, skeptic
from oracle.live.db import LiveDB
from oracle.live.hub import Hub

UTC = timezone.utc
T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


# ---------------------------------------------------------------- launches


def _frames(plume_v=0.0, plume_h=0.0, shift=0.0, seed=1):
    rng = np.random.default_rng(seed)
    la, lo = np.meshgrid(np.linspace(30, 27, 60), np.linspace(-82, -79, 60), indexing="ij")
    out = []
    for base, bump in ((235, plume_v), (285, plume_h)):
        fs = []
        for k in range(4):
            T = base + rng.normal(0, 0.4, la.shape)
            if k == 3:
                T[30, 31] += bump
            fs.append(launch.Frame("G19", "C", T0 + timedelta(minutes=5 * k), T, la + shift * (k == 3), lo))
        out.append(fs)
    return out


def test_a_plume_needs_both_bands():
    (p,) = launch.spots(*_frames(20, 25))
    assert abs(p.lat - 28.47) < 0.06 and p.vapour_k > 12 and p.heat_k > 12
    assert launch.spots(*_frames()) == []
    assert launch.spots(*_frames(20, 0)) == []  # a cloud top or moisture alone
    assert launch.spots(*_frames(0, 25)) == []  # a fire alone


def test_a_far_away_plume_is_not_this_pads_launch():
    p = launch.Plume("2026-03-01T12:15:00Z", 28.5, -80.6, "G19", "C", 20.0, 20.0)
    p.km_from_pad = 40.0
    assert launch.believable(p)
    p.km_from_pad = 350.0
    assert not launch.believable(p)
    p.km_from_pad = None
    assert not launch.believable(p)


# ---------------------------------------------------------------- orbits


def _history(step_m=0.0, days=40, noise_m=2.0):
    t = time.time() - 86400 * np.arange(days, 0, -0.5)
    a = 7100.0 + np.random.default_rng(2).normal(0, noise_m / 1000, len(t)) - 0.001 * np.arange(len(t))
    a[len(t) // 2 :] += step_m / 1000
    n = np.sqrt(orbit.MU / a**3) * 86400 / (2 * math.pi)
    return np.column_stack([t, n, np.full(len(t), 0.001), np.full(len(t), 98.6)])


def test_a_burn_stands_out_and_drag_does_not():
    assert orbit.burns(1, _history()) == []
    (b,) = orbit.burns(1, _history(400))
    assert 330 < b.da_m < 470
    assert abs(b.t - _history()[40, 0]) < 2 * 86400


def _geo(norad, name, owner, ma, intl):
    return {"norad": norad, "name": name, "owner": owner, "intl": intl, "epoch": time.time(), "n": 1.0027379, "e": 0.0001,
            "i": 0.05, "raan": 80.0, "argp": 10.0, "ma": ma, "bstar": 0.0}  # fmt: skip


def test_neighbours_need_different_owners():
    a = _geo(1, "COSMOS 9999", "CIS", 100.0, "2020-001A")
    near, far = _geo(2, "TESTSAT 1", "FR", 100.04, "2015-001A"), _geo(3, "TESTSAT 2", "FR", 102.0, "2016-001A")
    pairs = orbit.companions([a, near, far])
    assert [(p.a, p.b, p.state) for p in pairs] == [("COSMOS 9999", "TESTSAT 1", True)]
    assert 20 < pairs[0].min_km < 40  # 0.04 degrees of the belt is 29 km
    assert orbit.companions([a, {**near, "owner": "CIS"}]) == []


def test_only_state_craft_that_drift_are_moving():
    drift = 0.8 / 360
    rows = [
        _geo(1, "COSMOS 9999", "CIS", 1, "a") | {"n": 1.0027379 + drift},
        _geo(2, "TESTSAT 1", "FR", 1, "b") | {"n": 1.0027379 + drift},
    ]
    rows.append(_geo(3, "COSMOS 1111", "CIS", 1, "c"))
    assert [(m["name"], m["deg_per_day"]) for m in orbit.moving(rows)] == [("COSMOS 9999", 0.8)]


# ---------------------------------------------------------------- radar noise


def test_radar_weather_refuses_to_zoom_in():
    with pytest.raises(ValueError, match="whole regions"):
        rw.check_box((30, 45, 31, 46))


def _readings(shares):
    return [rw.Reading("x", "2026-01-01", f"2026-01-{i + 2:02d}", 20, 400, round(400 * s), s, 0, 0) for i, s in enumerate(shares)]


def test_louder_needs_a_real_change():
    calm = [0.10, 0.11, 0.09, 0.10, 0.12, 0.10, 0.11]
    assert rw.louder(_readings([*calm, 0.11]))["state"] == "usual"
    assert rw.louder(_readings([*calm, 0.30]))["state"] == "louder"
    assert rw.louder(_readings([*calm, 0.0]))["state"] == "quieter"
    assert rw.louder(_readings([0.0] * 7 + [0.009]))["state"] == "usual"  # the Sahara must not make news


# ---------------------------------------------------------------- the second ear


def test_the_ear_points_at_the_sound():
    rng, xy = np.random.default_rng(5), np.array([[0, 0], [0.9, 0.2], [0.3, 1.0], [-0.6, 0.5]])  # km
    n = int(60 * ear.RATE)
    src = np.convolve(rng.normal(size=n + 400), np.hanning(16), "same")  # inside the band it listens to
    az = math.radians(70)
    lead = (xy @ [math.sin(az), math.cos(az)]) / 0.34  # further towards the source hears it earlier
    t = np.arange(n) / ear.RATE
    x = np.array([np.interp(t + d + 5, np.arange(n + 400) / ear.RATE, src) for d in lead])
    like, frm = ear.beams(x, xy)
    assert np.median(like) > 0.8 and np.abs(ear.off(np.median(frm), 70)) < 6
    like, _ = ear.beams(rng.normal(size=(4, n)), xy)
    assert np.median(like) < ear.LIKENESS


def test_the_ear_never_claims_better_than_it_measured(monkeypatch):
    hit = ear.Heard.__new__(ear.Heard)
    hit.p, hit.dict = 0.0004, lambda: {}
    monkeypatch.setattr(ear, "hear", lambda k, *a, **kw: hit)
    d = ear.confirm(49, 27, T0)
    assert d["heard"] and d["p"] == ear.FLOOR
    hit.p = 0.03  # three arrays had three chances
    assert not ear.confirm(49, 27, T0)["heard"]


# ---------------------------------------------------------------- the Skeptic


def _sit(titles, country="France", place="Lyon, France", layer="conflict", **kw):
    r = [{"title": t, "outlet": f"o{i}.com", "url": "", "time": T0.isoformat(), "summary": ""} for i, t in enumerate(titles)]
    d = dict(id="s1", layer=layer, title=titles[0], lat=45.7, lon=4.8, place=place, country=country, first=T0, last=T0, severity=0.6,  # noqa: E501
             confidence=0.8, surprise=0.5, score=0.5, reports=r, outlets=len(r)) | kw  # fmt: skip
    s = fusion.Situation.__new__(fusion.Situation)
    for f in fusion.Situation.__dataclass_fields__.values():
        v = f.default_factory() if callable(getattr(f, "default_factory", None)) and f.default_factory.__class__ is type else None
        setattr(s, f.name, d.get(f.name, v if v is not None else getattr(fusion.Situation, f.name, None)))
    s.sensors, s.imagery, s.members, s.radius_km = kw.get("sensors", []), kw.get("imagery"), kw.get("members", []), 10
    return s


def kinds(s):
    return [o["kind"] for o in skeptic.attack(s)["objections"]]


def test_the_skeptic_leaves_a_sound_story_alone():
    a = skeptic.attack(
        _sit(
            [
                "Explosion in Lyon kills four",
                "Four dead after blast hits Lyon warehouse",
                "Lyon: rescuers search ruins after explosion",
            ]
        )
    )
    assert a["verdict"] == "stands" and a["objections"] == [] and a["confidence_after"] == 0.8
    # Someone else's country in the headline isn't a wrong pin when the pin's own place is named too.
    assert (
        kinds(_sit(["Two hurt in Houthi strike on Jizan", "Houthi missile hits Jizan"], "Saudi Arabia", "Jizan, Saudi Arabia"))
        == []
    )


@pytest.mark.parametrize(
    "want,titles,kw",
    [
        (
            "place",
            ["Pakistan suicide bombing kills 21", "Pakistan mourns after suicide bombing"],
            {"country": "Afghanistan", "place": "Paktika"},
        ),
        ("echo", ["Explosion in Lyon kills four people overnight"] * 6, {}),
        ("stale", ["Lyon marks tenth anniversary of deadly bombing", "Man sentenced over 2015 Lyon attack"], {}),
        ("talk", ["Minister warns of attacks in Lyon", "Group threatens Lyon"], {}),
        ("drill", ["Army stages live-fire drill near Lyon", "Lyon hosts rescue exercise"], {}),
        ("numbers", ["Lyon blast kills 3", "At least 90 killed in Lyon blast"], {}),
    ],
)
def test_the_skeptic_finds_each_fault(want, titles, kw):
    s = _sit(titles, **kw)
    a = skeptic.attack(s)
    assert want in [o["kind"] for o in a["objections"]]
    assert a["confidence_after"] < s.confidence and a["disproof"]


def test_seen_from_orbit_outweighs_doubts_about_the_wording():
    t = ["Explosion in Lyon kills four people overnight"] * 6
    before, seen, empty = (
        skeptic.attack(_sit(t, imagery=i))["doubt"] for i in (None, {"status": "confirmed"}, {"status": "nothing"})
    )
    assert seen < before < empty


def test_shaky_claims_go_to_the_satellites_first(monkeypatch, tmp_path):
    monkeypatch.setenv("ORACLE_BLACKBOX", str(tmp_path / "b.db"))
    h = Hub(LiveDB(tmp_path / "l.db"), cue=False)
    a, b = _sit(["Explosion in Lyon kills four"]), _sit(["Explosion in Lyon kills four"] * 6)
    a.id, b.id = "sound", "shaky"
    for s in (a, b):
        s.doubt = skeptic.attack(s)
    b.doubt["verdict"] = "shaky"
    h.situations = [a, b]
    monkeypatch.setattr(cue, "watchable", lambda s: True)
    assert cue.next_target(h).id == "shaky"


# ---------------------------------------------------------------- the rule loop


def _world(link, seed=4, n=190, m=14):
    rng = np.random.default_rng(seed)
    v = rng.gamma(2, 1, (n, m))
    if link:
        v[2:, 1] += 6 * (v[:-2, 0] > np.quantile(v[:, 0], 0.8))
    names = ["fight", "threat", "jam", "outage"]
    return [crucible.Series(names[j % 4], f"p{j}", v[:, j]) for j in range(m)]


def test_the_loop_finds_a_planted_rule_and_drops_noise():
    w = crucible.World(_world(True))
    good = {k for k, r in crucible.run(w).items() if r.state == "kept"}
    assert any(k.startswith(f"{w.keys[0]}>{w.keys[1]}+2") for k in good)
    kept = [sum(r.state == "kept" for r in crucible.run(crucible.World(_world(False, s))).values()) for s in range(3)]
    assert np.mean(kept) <= 4


def test_forecasts_never_use_their_own_week():
    s = _world(True)
    a, b = [], []
    crucible.run(crucible.World(s), log=a)
    cut = 150
    for x in s:
        x.values[cut:] = x.values[cut:][::-1]  # rewrite the future
    crucible.run(crucible.World(s), log=b)
    past = lambda log: [r[:4] for r in log if r[0] <= cut]
    assert past(a) and [r[:2] for r in past(a)] == [r[:2] for r in past(b)]
    assert np.allclose([r[2:4] for r in past(a)], [r[2:4] for r in past(b)])


def test_a_known_week_is_never_rewritten():
    d = {"ends": ["2026-01-07", "2026-01-14"], "keys": ["jam:x"], "values": [[1.0, None]]}
    ends, out = crucible.merge(
        d, ["2026-01-07", "2026-01-14", "2026-01-21"], [crucible.Series("jam", "x", np.array([9.0, 2.0, 3.0]))]
    )
    assert ends[-1] == "2026-01-21" and out[0].values.tolist() == [1.0, 2.0, 3.0]


def test_the_shipped_board_reads_and_admits_luck(tmp_path, monkeypatch):
    monkeypatch.setattr(crucible, "load", crucible.shipped)
    b = crucible.board()
    assert b["tally"]["kept"] > b["report"]["shuffled"]["kept_max"]
    assert b["report"]["shuffled"]["kept_mean"] > 0.3 * b["tally"]["kept"] and b["rules"][0]["text"].startswith("After")


# ---------------------------------------------------------------- the timer


def test_a_sense_that_fails_keeps_its_last_answer(monkeypatch, tmp_path):
    monkeypatch.setenv("ORACLE_BLACKBOX", str(tmp_path / "b.db"))
    h = Hub(LiveDB(tmp_path / "l.db"), cue=False)
    assert set(senses.due(h)) == set(senses.EVERY)
    monkeypatch.setitem(senses.STEPS, "orbits", lambda hub: {"satellites": 7})
    senses.run(h, "orbits")
    assert "orbits" not in senses.due(h)

    def broken(hub):
        raise OSError("down")

    monkeypatch.setitem(senses.STEPS, "orbits", broken)
    d = senses.run(h, "orbits")
    assert d["satellites"] == 7 and "down" in d["error"] and senses.latest(h, "orbits")["satellites"] == 7
    assert "orbits" not in senses.due(h)  # and it waits before knocking again


def test_new_pages_and_guards():
    from fastapi.testclient import TestClient

    from oracle.server import app

    c = TestClient(app)
    html = c.get("/").text
    for m in ("space", "radar", "rules"):
        assert f'data-mode="{m}"' in html
    assert c.get("/static/deep.js").status_code == 200
    assert c.get("/api/live/sense/loop").json()["rules"]  # the rules ship with Oracle
    assert c.get("/api/live/sense/nope").status_code == 422
    assert len(c.get("/api/live/pads").json()) == len(launch.PADS)
    assert c.post("/api/live/launch", json={"pad": "atlantis", "time": "2026-01-01T00:00:00Z"}).status_code == 404
    assert c.post("/api/live/launch", json={"pad": "canaveral", "time": "2999-01-01T00:00:00Z"}).status_code == 400


@pytest.mark.parametrize(
    "q,tool",
    [
        ("Which Russian satellites are sitting close to someone else's?", "orbit_watch"),
        ("Is radar noise louder anywhere?", "radar_weather"),
        ("What rules have you learned?", "learned_rules"),
    ],
)
def test_the_playbook_picks_the_new_instruments(monkeypatch, q, tool):
    from types import SimpleNamespace

    from oracle import agent

    seen = []
    monkeypatch.setattr(agent, "_run_tool", lambda inv, on, name, args: (seen.append(name) or {}, ""))
    assert agent._specialist(SimpleNamespace(question=q, toolbox=SimpleNamespace(evidence={}), engine="", answer=""), None)
    assert seen == [tool]


def test_a_trickling_archive_cannot_hold_up_the_answer():
    import httpx

    def drip():
        for _ in range(200):
            time.sleep(0.05)
            yield b"x" * 10

    c = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=drip())))
    t = time.monotonic()
    d = ear.confirm(49.0, 27.0, T0, c=c, wait_s=0.4)
    assert time.monotonic() - t < 3 and not d["heard"] and "3 of 3" in d["note"]
    assert "in reach" in ear.confirm(-30.0, 140.0, T0, c=c)["note"]
