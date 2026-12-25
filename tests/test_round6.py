"""Round 6: tripwire, dark ships, blast radar, clip check, night analyst. All offline."""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from oracle import clip, skyline
from oracle import darkfleet as D
from oracle.geo import AOI

T = datetime(2025, 2, 7, 5, 40, tzinfo=timezone.utc)
AREA = AOI.from_point(55.4, 11.0, 25, "belt")


# ------------------------------------------------------------------ dark ships


def _hull(lat, lon, length=120.0):
    return D.Hull(lat, lon, length, 20.0, 0.0, 20.0)


def _rows(mmsi, lat, lon, sog=0.0, cog=0.0, length=120.0):
    row = {"mmsi": mmsi, "lat": lat, "lon": lon, "sog": sog, "cog": cog, "length_m": length, "name": mmsi, "kind": "Tanker"}
    return [{**row, "t": T + timedelta(seconds=s)} for s in (-60, 60)]


def test_radar_draws_a_moving_ship_beside_its_wake():
    lat, lon = D.displaced(55.4, 11.0, 15, 78, ascending=True)  # sailing away from the radar
    assert 200 < np.hypot((lat - 55.4) * 110_574, (lon - 11.0) * 63_300) < 700
    still = D.displaced(55.4, 11.0, 0, 78, ascending=True)
    assert still == pytest.approx((55.4, 11.0))
    along = D.displaced(55.4, 11.0, 15, 348, ascending=True)  # along the track: no range speed, no shift
    assert abs(along[0] - 55.4) * 110_574 < 40


def test_silent_ship_is_dark_only_where_others_are_heard():
    rows = [r for i in range(4) for r in _rows(f"M{i}", 55.35 + i * 0.03, 11.0)]
    ships = D.at_moment(rows, T, True)
    hulls = [*(_hull(55.35 + i * 0.03, 11.0) for i in range(4)), _hull(55.45, 11.1), _hull(55.45, 10.9, 30)]
    lost = D.match(hulls, ships, AREA)
    assert [h.status for h in hulls] == ["broadcasting"] * 4 + ["dark", "small"]
    assert not lost
    alone = [_hull(55.45, 11.1)]
    D.match(alone, [], AREA)
    assert alone[0].status == "unknown"  # nobody was listening: never call it dark


def test_a_broadcast_without_a_ship_is_returned():
    ships = D.at_moment(_rows("GHOST", 55.5, 11.2) + _rows("REAL", 55.4, 11.0), T, True)
    lost = D.match([_hull(55.4, 11.0)], ships, AREA)
    assert [x.mmsi for x in lost] == ["GHOST"]


# ------------------------------------------------------------------ waters


def test_broadcasts_are_kept_and_found_again(tmp_path):
    from oracle.live import waters
    from oracle.live.db import LiveDB

    db = LiveDB(tmp_path / "l.db")
    w = waters.WATERS["finland"]
    t = datetime.now(timezone.utc) - timedelta(hours=2)
    ship = {"id": "230", "t": t.timestamp(), "lat": w.lat, "lon": w.lon, "kt": 9.0, "track": 80.0, "length_m": 183, "name": "X"}
    far = {**ship, "id": "231", "lat": 0.0, "lon": 0.0}
    assert waters.record(db, [ship, far], t.timestamp()) == 1
    got = waters.broadcasts(db, w, t)
    assert [(g["mmsi"], g["length_m"]) for g in got] == [("230", 183)]
    assert waters.broadcasts(db, w, t - timedelta(hours=12)) == []


# ------------------------------------------------------------------ tripwire


def test_model_learns():
    from oracle.live import tripwire as W

    rng = np.random.default_rng(1)
    x = rng.normal(size=(2400, len(W.FEATURES)))
    y = (x[:, 0] + 0.3 * rng.normal(size=2400) > 0).astype(float)
    m = W.fit(x, y)
    p = m.p(x)
    assert W.auc(p.ravel(), y.ravel()) > 0.95
    assert ((p >= 0) & (p <= 1)).all()
    assert W.auc(np.array([0.1, 0.9, 0.2, 0.8]), np.array([0, 1, 0, 1])) == 1.0


def test_shipped_forecast_is_ordered_and_carries_its_score(monkeypatch, tmp_path):
    from oracle.live import tripwire as W

    monkeypatch.setattr(W, "STATE", tmp_path / "none.json")
    W.shipped.cache_clear() if hasattr(W.shipped, "cache_clear") else None
    d = W.assess()
    assert len(d["hotspots"]) == 29
    for r in d["hotspots"]:
        assert 0 <= r["p400"] <= r["p100"] <= r["p25"] <= 1
        assert W.sentence(r)
    rep = d["report"]
    assert rep["toll"]["100"]["brier"] < rep["toll"]["100"]["brier_base_rate"]
    assert any(f["rank_day_before"] > 10 for f in rep["famous"])  # the misses are published too


def test_features_never_see_the_future():
    from oracle.live import tripwire as W

    h = W.shipped()["history"]
    p = W.panel(h)
    a = p.features()
    cut = len(p.days) - 40
    for f in ("dead", "out"):
        getattr(p, f)[cut:] = 999
    p.__dict__.pop("_cache", None)
    b = p.features()
    assert np.allclose(a[: cut - 1], b[: cut - 1], equal_nan=True)


# ------------------------------------------------------------------ blast radar


def test_change_statistic_finds_what_changed_and_ignores_noise():
    from oracle import blast

    rng = np.random.default_rng(2)
    before, after = rng.normal(-8, 1, (20, 60, 60)), rng.normal(-8, 1, (4, 60, 60))
    after[:, 20:30, 20:30] -= 5
    t = blast._t(before, after)
    assert t[20:30, 20:30].mean() > 4 * np.abs(np.delete(t, np.s_[15:35], 0)).mean()


# ------------------------------------------------------------------ clip check


def test_sun_position():
    el, az = clip.sun(51.4779, 0.0, datetime(2024, 6, 20, 12, 2, tzinfo=timezone.utc))
    assert el == pytest.approx(61.95, abs=0.15) and az == pytest.approx(180, abs=1.5)
    assert clip.sun(51.4779, 0.0, datetime(2024, 6, 20, 0, 2, tzinfo=timezone.utc))[0] < -10


def test_light_and_shadow_catch_a_wrong_hour():
    lt = {"brightness": 0.75, "sky_share": 0.4, "blue": 0.8, "grey": 0.1}
    noon, midnight = datetime(2024, 6, 20, 12, tzinfo=timezone.utc), datetime(2024, 12, 20, 0, tzinfo=timezone.utc)
    assert clip.check_light(lt, 51.5, 0.0, noon, True).status == "fits"
    assert clip.check_light(lt, 51.5, 0.0, midnight, True).status == "contradicts"
    assert clip.check_light(lt, 51.5, 0.0, midnight, False).status == "unclear"
    assert clip.check_shadow(0.53, 51.5, 0.0, noon, True).status == "fits"
    assert clip.check_shadow(0.53, 51.5, 0.0, midnight, True).status == "contradicts"  # the winter sun never gets that high


def test_file_tags_far_from_the_claim(tmp_path):
    im = Image.new("RGB", (64, 48), (90, 120, 200))
    ex = im.getexif()
    gps = ex.get_ifd(0x8825)
    gps[1], gps[2], gps[3], gps[4] = "N", (48.0, 51.0, 30.0), "E", (2.0, 17.0, 40.0)
    im.save(tmp_path / "a.jpg", exif=ex)
    c = clip.check_file(tmp_path / "a.jpg", 50.45, 30.52, None)
    assert c.status == "contradicts" and "km from the claimed place" in c.text
    assert clip.check_file(tmp_path / "a.jpg", 48.8583, 2.2945, None).status == "fits"
    im.save(tmp_path / "b.jpg")
    assert clip.check_file(tmp_path / "b.jpg", 1.0, 1.0, None).status == "unclear"


def test_verdict_never_says_genuine():
    checks = [clip.Check("light", "fits", "", {}), clip.Check("weather", "fits", "", {})]
    r = clip.Report(checks, 1.0, 2.0, None)
    assert "nothing proves the place" in r.verdict
    r.checks = [*checks, clip.Check("shadow", "contradicts", "", {})]
    assert r.verdict.startswith("Doesn't add up")


def test_skyline_finds_the_direction_and_stays_a_note(monkeypatch):
    rng = np.random.default_rng(3)
    az = np.arange(0, 360, skyline.AZ_STEP)
    hz = sum(rng.uniform(0.5, 2) * np.sin(np.radians(az * k + rng.uniform(0, 360))) for k in range(3, 30)) + 8
    fov, look = 60.0, 200.0
    x = np.linspace(-0.5, 0.5, 400)
    f = 0.5 / np.tan(np.radians(fov / 2))
    off = np.degrees(np.arctan(x / f))
    ang = np.interp((look + off) % 360, az, hz) - 5
    y = np.tan(np.radians(ang)) * f / np.cos(np.radians(off))
    r = skyline.Ridge(y, np.ones(400, bool), (400, 300))
    fit = skyline.match(r, hz)
    assert abs((fit.azimuth - look + 180) % 360 - 180) < 2 and fit.r2 > 0.95
    monkeypatch.setattr(skyline, "horizon", lambda *a, **k: hz)
    assert skyline.check_ridge(r, 45.0, 6.0).status == "note"  # however good, it is never evidence


# ------------------------------------------------------------------ night analyst


def test_evidence_moves_the_shares():
    from oracle.live import night

    q = night.Question("event", "x", 0, 0, "?", night.EVENT)
    even = {w["key"]: w["share"] for w in q.weigh()}
    assert len(set(even.values())) == 1
    q.add("outlets_many", n=9)
    many = {w["key"]: w["share"] for w in q.weigh()}
    first = next(iter(night.EVENT))
    assert many[first] > even[first]
    assert sum(many.values()) == pytest.approx(1, abs=0.02)
    q2 = night.Question("event", "x", 0, 0, "?", night.EVENT)
    q2.add("outlets_one")
    assert {w["key"]: w["share"] for w in q2.weigh()}[first] < even[first]
    assert all(len(r) in (len(night.EVENT), len(night.BUILDUP)) and min(r) > 0 for _, r in night.WEIGHTS.values())


# ------------------------------------------------------------------ web app and command line


@pytest.fixture
def web():
    from oracle.server import app

    with TestClient(app) as c:
        yield c


def test_pages_and_guards(web):
    html = web.get("/").text
    for m in ("brief", "trip", "dark", "blast", "clip"):
        assert f'data-mode="{m}"' in html
    for f in ("war.js", "intel.js", "live.js"):
        assert web.get(f"/static/{f}").status_code == 200
    assert web.post("/api/live/waters/atlantis").status_code == 404
    assert web.post("/api/live/blast", json={"lat": 0, "lon": 0, "date": "2999-01-01"}).status_code == 400
    assert web.post("/api/live/clip?name=x.exe", content=b"MZ").status_code == 400
    assert web.post("/api/live/clip?name=x.jpg", content=b"").status_code == 400
    assert web.get("/api/live/overflight?t=2020-01-01T00:00:00Z&lat=0&lon=0").status_code == 404


def test_tools_have_code_behind_them():
    from oracle.live.tools import LIVE_TOOLS, LiveTools

    names = {t["name"] for t in LIVE_TOOLS}
    assert {"tripwire", "dark_ships", "blast_radar"} <= names
    assert all(hasattr(LiveTools, f"t_{n}") for n in names)
    json.dumps(LIVE_TOOLS)


def test_commands_exist():
    import argparse

    from oracle.live import cli

    p = argparse.ArgumentParser()
    cli.register(p.add_subparsers())
    for a in (["tripwire", "--offline"], ["dark"], ["blast", "33.9,35.5", "2020-08-04"], ["clip", "x.mp4"], ["night", "--last"]):
        assert p.parse_args(a).fn


class _Blast:
    """What the callers use of a finished radar comparison."""

    damaged_ha, share, seen, after = 12.0, 0.12, True, ["2020-08-10"]
    blobs = [{"lat": 33.9, "lon": 35.5, "area_ha": 12.0}]

    def sentence(self):
        return "about 12 ha changed"


def test_blast_command_and_tool_run(monkeypatch, capsys, tmp_path):
    import argparse

    from oracle import blast
    from oracle.live import cli, cue
    from oracle.live.tools import LiveTools

    monkeypatch.setattr(blast, "detect_damage", lambda aoi, when, **k: _Blast())
    monkeypatch.setattr(cue, "save_blast", lambda b: "abc")
    monkeypatch.setattr(cue, "image_path", lambda *a: tmp_path / "x.png")
    cli.cmd_blast(argparse.Namespace(where="33.9,35.5", date="2020-08-04", radius=2.0))
    assert "12" in capsys.readouterr().out

    class Box(LiveTools):
        def add(self, *a, **k):
            return "E1"

        def _spot(self, where):
            return 33.9, 35.5, "Beirut", None

    assert Box().t_blast_radar("Beirut", "2020-08-04")["evidence"] == "E1"
    got = Box().t_tripwire("Sudan")
    assert got["hotspots"] and "AUC" in got["record"]


def test_clip_command_runs(monkeypatch, capsys, tmp_path):
    import argparse

    from oracle.live import cli

    Image.new("RGB", (64, 48), (90, 120, 200)).save(tmp_path / "a.jpg")
    monkeypatch.setattr(clip, "check", lambda *a, **k: clip.Report([clip.Check("light", "fits", "sun up", {})], None, None, None))
    cli.cmd_clip(argparse.Namespace(file=str(tmp_path / "a.jpg"), where=None, when="2024-06-20T12:00Z", shadow=None))
    assert "sun up" in capsys.readouterr().out


def test_a_hopeless_skyline_and_a_broken_test_leave_the_rest_standing(monkeypatch, tmp_path):
    monkeypatch.setattr(skyline, "horizon", lambda *a, **k: np.zeros(1800))
    monkeypatch.setattr(skyline, "match", lambda *a, **k: skyline.Fit(9e9, -1.0, 0.0, 0.0))
    r = skyline.Ridge(np.linspace(-0.1, 0.1, 400), np.ones(400, bool), (400, 300))
    v = skyline.check_ridge(r, 45.0, 6.0)
    assert v.status == "unclear" and v.fit is None

    monkeypatch.setattr(clip, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(skyline, "sky", lambda im: np.zeros((im.height, im.width), bool))
    monkeypatch.setattr(clip, "check_weather", lambda *a: 1 / 0)
    monkeypatch.setattr(clip, "check_skyline", lambda *a: clip.Check("skyline", "unclear", "x"))
    Image.new("RGB", (64, 48), (90, 120, 200)).save(tmp_path / "a.jpg")
    rep = clip.check(tmp_path / "a.jpg", 51.5, 0.0, datetime(2024, 6, 20, 12, tzinfo=timezone.utc))
    assert [c.name for c in rep.checks] == ["file", "reuse", "light", "weather", "skyline"]
    assert rep.checks[3].status == "unclear"
