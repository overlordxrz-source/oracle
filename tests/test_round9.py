"""Crystal, Flashpoint, the ship sweep and YOLO on open aerial photos. No network."""

import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from affine import Affine
from rasterio.crs import CRS

from oracle import detect, plain, sweep
from oracle.detect import Detection
from oracle.geo import AOI
from oracle.imagery import Grid
from oracle.live import aerial, flashpoint
from oracle.live.db import LiveDB
from oracle.live.hub import Hub
from oracle.models import Render, Scene
from oracle.objdet import HULL_GSD, trusted
from oracle.observations import VESSEL, Observation
from oracle.store import Store
from oracle.tools import Toolbox

UTC = timezone.utc


def _iso(days):
    return (datetime.now(UTC) + timedelta(days=days)).isoformat()


def _scene(sid="S2B_T18QUJ_20261224T154549_L2A", source="sentinel-2", gsd=10.0, **extra):
    r = Render(kind="rgb8", hrefs=["https://example.com/a.tif"])
    return Scene(id=sid, source=source, platform="Sentinel-2B", datetime=datetime(2026, 12, 24, 15, 47, tzinfo=UTC), gsd=gsd, bbox=(-77.0, 21.0, -76.0, 22.0),
                 geometry=None, cloud_cover=3.0, render=r, sensor="optical", license="open", attribution="x", extra=extra)  # fmt: skip


# ---------------------------------------------------------------- plain words


@pytest.mark.parametrize(
    "q, want",
    [
        ("ships off cuba", ("sweep_ships", {"where": "Cuba"})),
        ("any us navy ships near venezuela", ("sweep_ships", {"where": "Venezuela"})),
        ("is the us about to strike cuba?", ("flashpoint", {"country": "Cuba"})),
        ("i hear reports that the us might strike cuba", ("flashpoint", {"country": "Cuba"})),
        ("is israel going to hit iran", ("flashpoint", {"country": "Iran"})),
        ("show me toulon", ("sharpest_look", {"where": "Toulon"})),
        ("show me tokyo station", ("sharpest_look", {"where": "Tokyo station"})),
        ("show me 36.95,-76.33", ("sharpest_look", {"where": "36.95,-76.33"})),
        ("planes at geneva airport", ("sharpest_look", {"where": "Geneva airport"})),
        ("how many cars in tokyo", ("sharpest_look", {"cars": True, "where": "Tokyo"})),
        ("cars swept away by flash floods in DR Congo", None),
        ("what happened: US warship spotted near Cuba", None),
        ("find me a us aircraft carrier", None),
        ("what are the biggest things happening in the world right now?", None),
    ],
)
def test_short_requests_go_to_the_obvious_tool(q, want):
    assert plain.route(q) == want


def test_places_get_their_capitals_back_and_ordinary_words_do_not():
    assert plain.proper("ships off cuba") == "ships off Cuba"
    assert plain.proper("tell us what happened in sudan") == "tell us what happened in Sudan"
    assert plain.proper("Ships off Cuba") == "Ships off Cuba"


# ---------------------------------------------------------------- flashpoint


@pytest.mark.parametrize(
    "q, cc",
    [
        ("Will the U.S. invade Cuba in 2026?", "CU"),
        ("US x Cuba military clash in 2026?", "CU"),
        ("Iran Strike on Israel by February 28?", "IL"),
        ("Will the US and Iran be at war on January 1st, 2027?", "IR"),
        ("Will China invade Taiwan by end of 2026?", "TW"),
        ("NATO x Russia military clash by June 30, 2026?", "RU"),
        ("US announces end of Iranian blockade by July 24, 2026?", None),
        ("Will Russia invade another country in 2026?", None),
        ("Will the US strike 8 countries in 2026?", None),
    ],
)
def test_a_question_is_about_the_country_that_would_be_hit(q, cc):
    assert flashpoint.target(q) == cc


def _q(question, p, move=0.0, ends=6, by="Polymarket", vol=1e6):
    return {"id": question, "by": by, "question": question, "group": "", "p": p, "day_move": move, "ends": _iso(ends), "volume": vol, "url": "https://x"}


def test_the_board_leads_with_the_nearest_busy_question(tmp_path):
    h = Hub(LiveDB(tmp_path / "l.db"))
    h.db.put("odds", {"questions": [
        _q("US strike on Cuba by December 31?", 0.18, 0.1, 6, vol=7e6), _q("Will the U.S. invade Cuba in 2027?", 0.3, 0, 300, vol=9e6),
        _q("Will China invade Taiwan by March 31?", 0.01, 0, 90), _q("US strike on Cuba by last week?", 0.4, 0, -7),
    ]})  # fmt: skip
    (row,) = flashpoint.board(h)
    assert row["cc"] == "CU" and row["p"] == 0.18 and row["day_move"] == 0.1
    assert 20 < row["lat"] < 24  # pinned in Cuba, not in Washington


def test_verdicts():
    v = lambda *a: flashpoint.verdict(*a)[0]
    assert v(False, 0, [], 0) == "quiet"
    assert v(True, 0, [], 0) == "only talk"
    assert v(True, 2, [], 0) == "talk, and reported moves"
    assert v(True, 0, ["x"], 0) == "talk and movement"
    assert v(False, 0, ["x"], 0) == "movement, little talk"
    assert v(True, 3, ["x"], 2) == "already happening"


def test_track_record_covers_every_price():
    for p in (0.0, 0.03, 0.07, 0.18, 0.5, 0.7, 0.95, 1.0):
        b = flashpoint.track_record(p)
        assert b["from"] <= p < b["to"] and 0 <= b["came_true"] <= b["asked"]


# ---------------------------------------------------------------- the sweep


def _det(**kw):
    e = kw.pop("excess", {"blue": 0.1, "green": 0.1, "red": 0.1, "nir": 0.1})
    base = dict(lat=21.67, lon=-76.76, length_m=200.0, width_m=50.0, x=0.0, y=0.0, heading_deg=115.0, area_m2=8000.0, contrast=50.0, near_shore=False, standout=100.0,
                side_step=0.001, peak=0.3, sharp=0.36, excess=e)  # fmt: skip
    return Detection(**(base | kw))


def test_clouds_and_seaweed_are_told_from_ships():
    assert not detect._cloud_or_weed(_det())  # a bright grey hull stays
    assert detect._cloud_or_weed(_det(peak=0.1, sharp=0.24))  # small cloud
    assert detect._cloud_or_weed(_det(peak=0.13, excess={"blue": 0.001, "green": 0.022, "red": 0.017, "nir": 0.08}))  # sargassum
    assert detect._surf_or_swell(_det(side_step=0.0148, excess={"blue": 0.09, "green": 0.08, "red": 0.08, "nir": 0.06}))  # foam on a reef edge
    assert not detect._surf_or_swell(_det(side_step=0.0136, excess={"blue": 0.05, "green": 0.05, "red": 0.06, "nir": 0.07}))
    assert detect.hull_p(_det()) > 0.9 > 0.3 > detect.hull_p(_det(peak=0.08, sharp=0.22, width_m=150.0))
    assert detect.hull_p(_det(length_m=40.0)) is None  # not judged below 70 m


def test_lone_spots_finds_a_ship_and_skips_a_field_of_clouds():
    rng = np.random.default_rng(3)
    nir = rng.normal(0.02, 0.002, (1600, 1600)).astype(np.float32)
    nir[400:403, 400:410] = 0.3  # a 200 m hull, alone
    for y, x in rng.integers(1000, 1500, (260, 2)):
        nir[y : y + 4, x : x + 5] = 0.25  # clouds, crowded together
    g = Grid(CRS.from_epsg(32618), Affine(20, 0, 300000, 0, -20, 2400000), 1600, 1600)
    got = sweep.lone_spots(nir, np.full(nir.shape, 6.0, np.float32), g)
    assert 180 <= got[0][2] <= 230 and got[0][0] == pytest.approx(21.62, abs=0.01)  # the hull first
    assert len(got) <= 3  # of 260 clouds only a stray at the edge of the field may pass


# ---------------------------------------------------------------- live pictures


def test_boxes_land_where_the_object_is(tmp_path):
    tb = Toolbox(Store(tmp_path / "o.db"))
    f = tb.frame(_scene(), 21.67, -76.76, 1000, "close")
    assert f["id"] == 1 and "size_m=1000" in f["img"] and f["boxes"] == []
    d = _det(lat=21.67 + 250 / 110_574)  # 250 m north of the middle
    tb.box(f, d, "ship", 0.9, d.heading_deg)
    b = f["boxes"][0]
    assert b["x"] == pytest.approx(0.5, abs=0.01) and b["y"] == pytest.approx(0.25, abs=0.01) and b["l"] == pytest.approx(0.2)


def test_sweep_tool_shows_pictures_and_ships_as_they_come(tmp_path, monkeypatch):
    s, d = _scene(), _det()

    def fake(where, days=10, on=None, budget_s=60):
        on("scan", {"scene": s, "spots": [(21.5, -76.5, 200.0)]})
        hit = sweep.Hit(d, s)
        on("ship", {"hit": hit})
        return sweep.Sweep("Cuba", [hit], [s], 5, 1, 2, 30, 12.0)

    monkeypatch.setattr(sweep, "sweep", fake)
    tb = Toolbox(Store(tmp_path / "o.db"))
    r = tb.t_sweep_ships("Cuba")
    assert [f["kind"] for f in tb.frames] == ["scan", "close"] and tb.frames[1]["boxes"][0]["conf"] > 0.9
    assert len(r["ships"]) == 1 and tb.evidence[r["ships"][0]["evidence"]].data["frame"] == 2
    assert any("cloudy" in g for g in r["gaps"]) and any("weren't checked" in g for g in r["gaps"])


# ---------------------------------------------------------------- YOLO on open aerial photos


def test_deliberate_pixelation_is_noticed():
    rng = np.random.default_rng(0)
    tex = rng.integers(30, 200, (64, 64, 3), np.uint8)
    blocks = np.repeat(np.repeat(tex, 10, 0), 10, 1)
    assert aerial.blurred(np.dstack([blocks, np.full(blocks.shape[:2], 255, np.uint8)]))
    noise = np.clip(np.cumsum(rng.normal(0, 9, (640, 640, 3)), 1) + 120, 0, 255).astype(np.uint8)
    assert not aerial.blurred(np.dstack([noise, np.full(noise.shape[:2], 255, np.uint8)]))


def test_commands_exist():
    from oracle.cli import build_parser

    p = build_parser()
    assert p.parse_args(["flash", "Cuba"]).country == ["Cuba"] and p.parse_args(["coast", "Cuba"]).days == 10


def test_view_only_photos_are_never_read():
    assert "ortho-jp" not in aerial.OPEN
    with pytest.raises(ValueError):
        aerial.look(_scene(source="ortho-jp", gsd=0.5), AOI.from_point(35.68, 139.76, 0.5))
    z, x0, y0, x1, y1 = aerial.tile_range(AOI.from_point(46.2377, 6.108, 0.75), 20)
    assert z == 18 and (x1 - x0 + 1) * (y1 - y0 + 1) <= aerial.MAX_TILES


def test_the_coarse_pass_is_only_believed_for_big_hulls():
    o = lambda m: Observation(cls=VESSEL, lat=0, lon=0, time=datetime.now(UTC), scene_id="s", source="naip", detector="y", confidence=0.5, length_m=m)
    assert trusted(o(330), HULL_GSD, {VESSEL}) and not trusted(o(30), HULL_GSD, {VESSEL}) and trusted(o(30), 0.75, {VESSEL})


# ---------------------------------------------------------------- the page


def test_crystal_is_its_own_page_and_the_map_stays():
    from fastapi.testclient import TestClient

    from oracle.server import app

    c = TestClient(app, base_url="http://127.0.0.1:8000")
    page = c.get("/crystal")
    assert page.status_code == 200 and 'id="ask"' in page.text
    assert 'id="ask"' not in c.get("/").text
    for f in ("crystal.js", "crystal.css", "land.json"):
        assert c.get(f"/static/{f}").status_code == 200


def test_a_strike_question_is_answered_without_a_model(tmp_path, monkeypatch):
    from oracle import agent

    def fake(self, name, args):
        if name == "flashpoint":
            e = self.add("derived", "flashpoint", "Cuba: only talk.")
            return {"evidence": e, "verdict": "only talk", "line": "Nothing moves.", "facts": [], "blind": ["Orders"], "country": "Cuba", "cc": "CU"}
        time.sleep(0.01)
        e = self.add("derived", "sweep_ships", "2 ships off Cuba")
        return {"evidence": e, "ships": [], "gaps": ["Hours old."]}

    monkeypatch.setattr(Toolbox, "call", fake)
    inv = agent.investigate("is the us about to strike cuba", Store(tmp_path / "o.db"), False)
    assert inv.status == "done" and "**only talk**" in inv.answer and "2 ships off Cuba" in inv.answer and "orders" in inv.answer
    assert {s["tool"] for s in inv.steps if s["type"] == "tool"} == {"flashpoint", "sweep_ships"}
