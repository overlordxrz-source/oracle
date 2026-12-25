import json
import sqlite3
from datetime import datetime, timezone

import pytest

from oracle.live.blackbox import BlackBox
from oracle.live.model import Signal


def item(ref, event, **data):
    return (ref, "signal.quake", "usgs", event, data)


@pytest.fixture
def box(tmp_path):
    b = BlackBox(tmp_path / "bb.db")
    yield b
    b.close()


def test_as_of_never_shows_what_had_not_arrived(box):
    box.add([item("a", 100, mag=5.0)], known=110)
    box.add([item("a", 100, mag=5.6)], known=200)  # revised later
    box.add([item("b", 105, mag=4.0)], known=300)  # happened early, heard about late
    assert box.as_of(109) == []
    assert [e["data"]["mag"] for e in box.as_of(150)] == [5.0]
    assert [e["data"]["mag"] for e in box.as_of(250)] == [5.6]
    assert {e["ref"] for e in box.as_of(300)} == {"a", "b"}


def test_same_thing_twice_is_one_entry_and_clock_never_runs_back(box):
    assert box.add([item("a", 1, m=1)], known=100) == 1
    assert box.add([item("a", 1, m=1)], known=101) == 0
    box.add([item("b", 1, m=1)], known=50)  # the computer's clock was set back
    assert [e["known_ms"] for e in box.entries()] == [100_000, 100_000]


@pytest.mark.parametrize("sql", ["UPDATE entries SET known_ms=1 WHERE seq=2", "DELETE FROM entries WHERE seq=2"])
def test_append_only_and_tampering_is_found(box, sql):
    box.add([item(str(k), k, m=k) for k in range(5)], known=100)
    assert box.verify()["ok"] and box.verify()["checked"] == 5
    with pytest.raises(sqlite3.IntegrityError):
        box.con.execute(sql)
    box.con.execute("DROP TRIGGER no_edit")
    box.con.execute("DROP TRIGGER no_drop")
    box.con.execute(sql)
    v = box.verify()
    assert not v["ok"] and v["broken_at"] in (2, 3)


def test_failed_write_leaves_nothing_behind(box):
    with pytest.raises(ValueError):
        box.add([item("a", 1, m=1), item("b", 1, m=float("nan"))], known=5)
    assert box.head()["entries"] == 0 and box.verify()["ok"]


def test_export_is_ordered_linked_and_never_received_before_it_happened(box, tmp_path):
    box.add([item("a", 100, m=1)], known=110)
    box.add([item("a", 100, m=2), item("launch", 900, m=0)], known=120)
    out = tmp_path / "x.jsonl"
    r = box.export(out)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert r["written"] == 3 and r["dated_ahead"] == 1
    assert rows[1]["revision_of"] == rows[0]["event_id"]
    assert all(x["source_timestamp_ms"] <= x["received_timestamp_ms"] for x in rows)
    assert rows[2]["payload"]["event_ms"] == 900_000
    assert box.export(out, after=r["next_after"])["written"] == 0


def test_signals_round_trip(box):
    s = Signal("x1", "usgs", "quake", datetime(2026, 1, 1, tzinfo=timezone.utc), 1.0, 2.0, "M5")
    assert box.add_signals([s]) == 1 and box.add_signals([s]) == 0
    assert Signal.from_dict(next(box.entries(kind="signal"))["data"]) == s


def test_every_strait_reading_is_sealed_once(tmp_path, monkeypatch):
    from oracle.live import ripple

    n = 60 * 7
    quiet = [30.0 + (i % 3) for i in range(n)]
    cut = quiet[:-7] + [6.0] * 7
    d = {"first": "2025-01-01", "days": n, "straits": {k: dict.fromkeys(ripple.KINDS, v) for k, v in (("A", quiet), ("B", cut))}}
    monkeypatch.setattr(ripple, "fetch", lambda: d)
    b = BlackBox(tmp_path / "b.db")
    assert b.add(ripple.to_seal()) == 2 * len(ripple.KINDS)
    assert b.add(ripple.to_seal()) == 0  # nothing new, nothing written
    rows = {e["data"]["strait"]: e["data"] for e in b.entries(kind="economy.strait")}
    assert rows["B"]["alarm"] and rows["B"]["change"] < -0.7 and not rows["A"]["alarm"]
    b.close()
