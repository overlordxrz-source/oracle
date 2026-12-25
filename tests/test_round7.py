"""Shockwave, Pulse, Ripple, Odds and the black box in the hub. No network."""

import json
import math
import struct
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from oracle import mseed, pulse, shockwave
from oracle.live import odds, ripple
from oracle.live.blackbox import BlackBox
from oracle.live.db import LiveDB
from oracle.live.model import Signal

UTC = timezone.utc
T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


# ---------------------------------------------------------------- miniSEED


def _steim1(x, last=None):
    """One record of 32-bit differences: simplest valid Steim 1."""
    d = [0, *np.diff(x).tolist()]
    words = [0, int(x[0]), int(x[-1] if last is None else last)]
    codes = 0
    frames = []
    for k in d:
        if len(words) == 16:
            words[0] = codes
            frames.append(words)
            words, codes = [0], 0
        codes |= 3 << (30 - 2 * len(words))
        words.append(int(k))
    words[0] = codes
    frames.append(words + [0] * (16 - len(words)))
    return b"".join(struct.pack(">I15i", f[0], *f[1:]) for f in frames)


def record(x, sec=0, rate=20, last=None):
    body = _steim1(np.asarray(x), last)
    size = 512
    while size < 64 + len(body):
        size *= 2
    head = b"000001D " + b"TEST " + b"  " + b"BHZ" + b"XX"
    head += struct.pack(">HHBBBBHHhhBBBBiHH", 2026, 60, 12, 0, sec, 0, 0, len(x), rate, 1, 0, 0, 0, 1, 0, 64, 48)
    head += struct.pack(">HHBBBB", 1000, 0, 10, 1, int(math.log2(size)), 0)
    return (head.ljust(64, b"\0") + body).ljust(size, b"\0")


def test_mseed_round_trip_with_a_gap():
    a, b = np.arange(40) ** 2 - 300, np.arange(40)[::-1] * -7
    tr, bad = mseed.read(record(a) + record(b, sec=3))
    assert bad == 0 and len(tr) == 1 and tr[0].id == "XX.TEST..BHZ" and tr[0].rate == 20
    assert tr[0].start == T0.timestamp()
    assert np.array_equal(tr[0].data[:40], a) and np.array_equal(tr[0].data[60:], b) and np.isnan(tr[0].data[40:60]).all()


def test_mseed_drops_a_record_that_fails_its_own_check_and_survives_junk():
    tr, bad = mseed.read(record([1, 2, 3], last=99))
    assert tr == [] and bad == 1
    assert mseed.read(b"\x00" * 600)[0] == [] and mseed.read(b"")[0] == []
    assert mseed.read(b"<html>not seismic data</html>" * 20)[0] == []


# ---------------------------------------------------------------- shockwave


def world(blast=None, seed=1, n=14, mag=1.0, minutes=8):
    """Stations around (50, 30) with noise, and maybe one explosion (lat, lon, seconds after T0)."""
    rng = np.random.default_rng(seed)
    a = T0 - timedelta(minutes=minutes / 2)
    start, rate = a.timestamp() - 120, 20.0
    sts, trs = [], {}
    for i in range(n):
        az, km = rng.uniform(0, 2 * math.pi), rng.uniform(40, 260)
        la, lo = 50 + km * math.cos(az) / 111.2, 30 + km * math.sin(az) / 71.5
        s = shockwave.Station("t", "XX", f"S{i}", "", "BHZ", la, lo, 1e9, km, math.degrees(az) % 360)
        t = start + np.arange(int((minutes * 60 + 330) * rate)) / rate
        x = rng.normal(0, 100, len(t))
        if blast:
            d = float(shockwave.dist_km(blast[0], blast[1], la, lo))
            for wave, amp in (("P", 1.0), ("S", 1.6)):
                q = t - (T0.timestamp() + blast[2] + float(shockwave.travel_s(d, wave)))
                x += np.where(q > 0, mag * amp * 4e4 / (d / 50) * np.exp(-np.maximum(q, 0) / 6) * np.sin(2 * np.pi * 4 * q), 0)
        sts.append(s)
        trs[s.key] = mseed.Trace(f"XX.S{i}..BHZ", start, rate, x)
    return sts, trs, a, a + timedelta(minutes=minutes)


def test_travel_times():
    assert float(shockwave.travel_s(58)) == pytest.approx(10.0)
    # head wave under a 35 km crust, by hand: 235/8.04 + 40*sqrt(1/5.8^2-1/8.04^2) + 30*sqrt(1/6.5^2-1/8.04^2)
    assert float(shockwave.travel_s(235)) == pytest.approx(36.72, abs=0.05)
    d = np.linspace(1, 900, 300)
    assert (np.diff(shockwave.travel_s(d)) > 0).all() and (shockwave.travel_s(d, "S") > shockwave.travel_s(d)).all()


def test_blast_is_timed_and_placed():
    sts, trs, a, b = world((50.2, 30.3, 31.0))
    h = shockwave.analyse(sts, trs, 50, 30, a, b)
    assert h.found and h.chance < 1e-4 and h.magnitude is not None
    assert abs((h.time - T0).total_seconds() - 31) < 1.5
    assert shockwave.dist_km(50.2, 30.3, h.lat, h.lon) < 6
    assert "Explosions, quarry blasts" in h.sentence()
    json.dumps(h.to_dict(), allow_nan=False)


@pytest.mark.parametrize("seed", [2, 3, 4])
def test_noise_is_not_a_blast_and_silence_states_its_limit(seed):
    sts, trs, a, b = world(seed=seed)
    h = shockwave.analyse(sts, trs, 50, 30, a, b)
    assert not h.found and h.limit is not None and str(h.limit) in h.sentence()


def test_too_few_stations_says_so():
    sts, trs, a, b = world((50.2, 30.3, 31.0), n=3)
    h = shockwave.analyse(sts, trs, 50, 30, a, b)
    assert not h.found and "too few" in h.sentence()


# ---------------------------------------------------------------- pulse


def heat(stop=None, n=1100, seed=0):
    """Six plants under one sky; the first may stop. Returns detections as pulse.parse gives them."""
    rng = np.random.default_rng(seed)
    d0 = datetime(2023, 1, 1).toordinal()
    clear = rng.random(n) < 0.55
    clear[700:735] = False  # five weeks of cloud over everyone
    rows = []
    for k in range(6):
        for i in np.flatnonzero(clear & (rng.random(n) < 0.7)):
            if k == 0 and stop is not None and i >= stop:
                continue
            rows.append((50 + k * 0.4 + rng.normal(0, 0.002), 10 + rng.normal(0, 0.002), d0 + i, 5.0))
    return np.array(rows), d0, n


def test_plant_that_stops_is_found_and_dated():
    pts, d0, n = heat(stop=900)
    s = pulse.sites(pts, d0, n)
    assert len(s) == 6
    i = min(range(6), key=lambda j: s[j].lat)
    got = pulse.went_cold(s[i], pulse.sky(s, i))
    assert len(got) == 1 and 890 <= got[0][1] < 900 and got[0][0] < 960
    assert all(not pulse.went_cold(s[j], pulse.sky(s, j)) for j in range(6) if j != i)


def test_weeks_of_cloud_are_not_a_shutdown():
    pts, d0, n = heat()
    s = pulse.sites(pts, d0, n)
    assert all(not pulse.went_cold(x, pulse.sky(s, i)) for i, x in enumerate(s))


def test_verdict_uses_only_the_past():
    pts, d0, n = heat(stop=900)
    s = pulse.sites(pts, d0, n)
    i = min(range(6), key=lambda j: s[j].lat)
    full = pulse.silence(s[i], pulse.sky(s, i), 850)
    s[i].seen[851:] = False
    assert pulse.silence(s[i], pulse.sky(s, i), 850)["state"] == full["state"] == "running"


def test_wildfire_is_not_a_plant_and_names_avoid_museums():
    d0 = datetime(2023, 1, 1).toordinal()
    burn = np.array([(40 + i * 1e-4, 5, d0 + 200 + i // 5, 80.0) for i in range(300)])
    assert pulse.sites(burn, d0, 700) == []
    rows = [
        ("Steel Museum", "museum", 0.1),
        ("Q123", "steel mill", 0.2),
        ("Old Solar Park", "photovoltaic power station", 0.3),
        ("The Works", "steel mill", 1.0),
    ]
    assert pulse.label(rows) == ("The Works", "steel mill")
    assert pulse.label([("Etna", "stratovolcano", 6.0), ("Mill", "factory", 1.0)])[1] == "volcano"
    assert pulse.label([]) == ("", "")


# ---------------------------------------------------------------- ripple


def ships(shock=False, weeks=200, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.poisson(50 * 7, (weeks, 8)) / 7.0
    if shock:
        w[150:, 0] *= 0.4
        w[151:, 1] *= 1.6
    return [f"s{i}" for i in range(8)], w


def test_ripple_flags_a_blocked_strait_without_the_future():
    names, w = ships(shock=True)
    assert ripple.off_normal(names, w, 149) == []
    r = ripple.off_normal(names, w, 153)
    assert {x["strait"] for x in r} == {"s0", "s1"} and next(x for x in r if x["strait"] == "s0")["change"] < -0.5
    before = ripple.off_normal(names, w, 153)
    w[154:] = 0
    assert ripple.off_normal(names, w, 153) == before


def test_ripple_links_need_more_than_luck():
    names, w = ships(seed=3)
    assert len(ripple.links(names, w, shuffles=100)) <= 1
    rng = np.random.default_rng(1)
    beat = np.cumsum(rng.normal(0, 0.12, 200)) * 0.5
    w[:, 2] *= np.exp(beat)
    w[:, 5] *= np.exp(-beat)
    top = ripple.links(names, w, shuffles=100)[0]
    assert {top["from"], top["to"]} == {"s2", "s5"} and top["r"] < 0


def test_ripple_table_keeps_gaps():
    rows = [{"date": f"2026-01-{d:02d}", "portname": "A", "n_total": d, "n_tanker": 0, "n_container": 1} for d in (1, 2, 4)]
    t = ripple.tabulate(rows)
    assert t["days"] == 4 and t["straits"]["A"]["all"] == [1, 2, None, 4]
    with pytest.raises(ValueError):
        ripple.tabulate([])


# ---------------------------------------------------------------- odds


class FakeHub:
    def __init__(self, tmp):
        self.db, self.box, self.situations = LiveDB(tmp / "l.db"), BlackBox(tmp / "b.db"), []


@pytest.fixture
def h(tmp_path):
    x = FakeHub(tmp_path)
    yield x
    x.db.close()
    x.box.close()


POLY = {
    "slug": "x",
    "title": "Iran",
    "markets": [
        {
            "id": "1",
            "question": "Will the U.S. invade Iran before 2027?",
            "outcomes": '["Yes", "No"]',
            "outcomePrices": '["0.2", "0.8"]',
            "volumeNum": 90000,
            "endDate": "2027-01-01T00:00:00Z",
            "closed": False,
            "oneDayPriceChange": 0.11,
            "description": "rules",
        },
        {"id": "2", "question": "Who wins?", "outcomes": '["A", "B"]', "outcomePrices": '["0.2", "0.8"]'},
        {"id": "3", "question": "Broken", "outcomes": None},
    ],
}


def q(i=1, p=0.2):
    x = odds.parse_poly([POLY])[0]
    return {**x, "id": f"poly-{i}", "p": p, "lat": None, "lon": None, "place": ""}


def test_market_parsers():
    got = odds.parse_poly([POLY])
    assert [x["id"] for x in got] == ["poly-1"] and got[0]["p"] == 0.2 and got[0]["answer"] is None
    done = json.loads(json.dumps(POLY))
    done["markets"][0] |= {"closed": True, "outcomePrices": '["0", "1"]'}
    assert odds.parse_poly([done])[0]["answer"] == 0
    m = odds.parse_mani(
        [
            {
                "id": "a",
                "question": "Q",
                "outcomeType": "BINARY",
                "probability": 0.4,
                "resolution": "YES",
                "isResolved": True,
                "closeTime": 1.8e12,
            },
            {"id": "b", "question": "Q", "outcomeType": "MULTIPLE_CHOICE"},
        ]
    )
    assert len(m) == 1 and m[0]["answer"] == 1


@pytest.mark.parametrize("text", ["no json", '{"why": "x"}', '{"p": "maybe"}', '{"p": 7}', '{"p": NaN}'])
def test_bad_model_answers_are_refused(text):
    with pytest.raises(ValueError):
        odds.read_answer(text)


def test_forecast_never_sees_the_price_and_is_sealed(h, monkeypatch):
    seen = {}

    def fake(d, system=""):
        seen.update(d)
        return 'Sure: {"p": 0.03, "why": "rare"}'

    monkeypatch.setattr("oracle.brief.render_llm", fake)
    f = odds.forecast(h, q(p=0.4321))
    assert f["oracle"] == 0.03 and f["market"] == 0.4321
    assert (
        "0.4321" not in json.dumps(seen) and "price" not in json.dumps(seen).lower() and "market" not in json.dumps(seen).lower()
    )
    assert h.box.head()["entries"] == 1 and h.box.verify()["ok"]


def test_only_first_forecast_before_the_answer_counts(h):
    say = lambda i, p, t: h.box.add(
        [
            (
                f"forecast:poly-{i}",
                "forecast.question",
                "oracle",
                t,
                {"id": f"poly-{i}", "question": "Q", "oracle": p, "market": 0.5},
            )
        ],
        known=t,
    )  # noqa: E731
    say(1, 0.2, 100)
    say(1, 0.99, 200)  # a later change of mind
    h.box.add(
        [
            ("answer:poly-1", "answer", "polymarket", 300, {"id": "poly-1", "answer": 1}),
            ("answer:poly-2", "answer", "polymarket", 300, {"id": "poly-2", "answer": 1}),
        ],
        known=300,
    )
    say(2, 0.99, 400)  # after the answer was known
    s = odds.score(h.box)
    assert s["closed"] == 1 and s["oracle"] == 0.64 and s["market"] == 0.25 and not s["enough"]


def test_update_seals_only_moves_and_board_lists_jumps(h, monkeypatch):
    qs = [q(1), q(2, 0.5)]
    monkeypatch.setattr(odds, "fetch", lambda: qs)
    assert odds.update(h) == 2 and h.box.head()["entries"] == 2
    odds.update(h)
    assert h.box.head()["entries"] == 2
    qs[0] = q(1, 0.3)
    odds.update(h)
    assert h.box.head()["entries"] == 3
    b = odds.board(h)
    assert b["jumps"] and "rules" not in b["questions"][0]


# ---------------------------------------------------------------- hub and API


def test_hub_seals_what_it_hears_and_a_broken_box_does_not_stop_it(tmp_path, monkeypatch):
    from oracle.live.hub import Hub

    monkeypatch.delenv("ORACLE_BLACKBOX", raising=False)
    hub = Hub(LiveDB(tmp_path / "live.db"), cue=False)
    s = Signal("a", "usgs", "quake", datetime.now(UTC), 1, 2, "M6 quake", severity=0.8)
    hub.ingest([s])
    assert hub.box.path == tmp_path / "blackbox.db" and hub.box.head()["entries"] == 1
    hub.box.close()
    s2 = Signal("b", "usgs", "quake", datetime.now(UTC), 1, 2, "M7 quake", severity=0.9)
    assert hub.ingest([s2]) == 1 and "b" in hub.signals
    hub.stop()


def test_api_routes():
    from fastapi.testclient import TestClient

    from oracle.server import app

    c = TestClient(app)
    assert c.get("/api/live/blackbox?check=true").json()["check"]["ok"]
    r = c.get("/api/live/blackbox/at", params={"t": "2020-01-01T00:00:00Z"}).json()
    assert r["situations"] == [] and r["signals"] == 0
    assert set(c.get("/api/live/odds").json()) == {"at", "jumps", "questions", "score"}
    assert c.post("/api/live/odds/nope").status_code == 404
    assert c.post("/api/live/listen", json={"lat": 1, "lon": 1, "time": "2999-01-01T00:00:00Z"}).status_code == 400
    assert c.post("/api/live/pulse", json={"country": "../../etc"}).status_code in (200, 422)
    assert c.get("/api/live/ripple?kind=bogus").status_code == 422


def test_moment_reads_dates_in_plain_words():
    from oracle.agent import moment

    want = datetime(2020, 8, 4, 15, 5, tzinfo=timezone.utc)
    said = ("blast at Beirut on 4 August 2020 around 15:05 UTC", "Beirut, August 4th, 2020, 15:05", "2020-08-04T15:05Z blast")
    for q in said:
        t, clock, rest = moment(q)
        assert (t, clock) == (want, True) and "2020" not in rest
    assert moment("explosion in Beirut in May")[0] is None and moment("31 February 2020 12:00")[0] is None
    assert moment("blast on 4 August 2020")[1] is False


def test_without_a_model_a_dated_blast_goes_to_the_seismometers(tmp_path, monkeypatch):
    from oracle import agent
    from oracle.store import Store

    ran = []

    def tool(inv, on_step, name, args):
        ran.append((name, args))
        if name == "listen_for_blast":
            inv.toolbox.add("observation", name, "Beirut: Ground shock", time="2020-08-04", lat=33.9, lon=35.5)
            return {"text": "Ground shock"}, None
        return {}, "not in this test"

    monkeypatch.setattr(agent, "_run_tool", tool)
    st = Store(tmp_path / "s.db")
    inv = agent.investigate("Did anything explode near Beirut on 4 August 2020 around 15:05 UTC?", store=st, use_llm=False)
    assert ran == [("listen_for_blast", {"where": "Beirut", "time": "2020-08-04T15:05:00+00:00"})]
    assert "Ground shock [E" in inv.answer and not inv.provenance.get("unknown")
    ran.clear()
    inv = agent.investigate("Was there an explosion near Beirut on 4 August 2020?", store=st, use_llm=False)
    assert not ran and "time of day" in inv.answer
