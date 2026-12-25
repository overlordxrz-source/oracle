"""What the world looked like: signals, situations and positions, kept for baselines and replay."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..config import CACHE_DIR
from .model import Signal

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals(id TEXT PRIMARY KEY, source TEXT, layer TEXT, t REAL, data TEXT);
CREATE INDEX IF NOT EXISTS sig_t ON signals(t);
CREATE TABLE IF NOT EXISTS frames(kind TEXT, t REAL, data BLOB, PRIMARY KEY(kind, t));
CREATE TABLE IF NOT EXISTS looks(key TEXT PRIMARY KEY, sit TEXT, t REAL, data TEXT);
CREATE INDEX IF NOT EXISTS looks_sit ON looks(sit);
CREATE TABLE IF NOT EXISTS state(k TEXT PRIMARY KEY, v TEXT);
"""
KEEP_DAYS = {"signals": 45, "situations": 45, "movers": 14, "ais": 6}


class LiveDB:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = str(path or os.environ.get("ORACLE_LIVE_DB") or CACHE_DIR / "live.db")
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.con = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("PRAGMA synchronous=NORMAL")
        self.con.executescript(SCHEMA)

    def add(self, sigs: list[Signal]) -> int:
        rows = [(s.id, s.source, s.layer, s.time.timestamp(), json.dumps(s.to_dict(), separators=(",", ":"))) for s in sigs]
        with self.lock, self.con:
            before = self.con.total_changes
            self.con.executemany(
                "INSERT INTO signals VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET t=excluded.t, data=excluded.data "
                "WHERE excluded.data != signals.data",
                rows,
            )
            return self.con.total_changes - before

    def signals(
        self, since: datetime, until: datetime | None = None, layer: str | None = None, source: str | None = None
    ) -> list[Signal]:
        q, a = "SELECT data FROM signals WHERE t >= ?", [since.timestamp()]
        if until:
            q, a = q + " AND t <= ?", [*a, until.timestamp()]
        if layer:
            q, a = q + " AND layer = ?", [*a, layer]
        if source:
            q, a = q + " AND source = ?", [*a, source]
        with self.lock:
            rows = self.con.execute(q + " ORDER BY t", a).fetchall()
        return [Signal.from_dict(json.loads(r[0])) for r in rows]

    def oldest(self, source: str) -> datetime | None:
        with self.lock:
            r = self.con.execute("SELECT MIN(t) FROM signals WHERE source = ?", (source,)).fetchone()
        return datetime.fromtimestamp(r[0], timezone.utc) if r and r[0] else None

    # frames: whole snapshots, compressed, for replay
    def frame(self, kind: str, data: object, t: float | None = None) -> None:
        blob = zlib.compress(json.dumps(data, separators=(",", ":")).encode(), 6)
        with self.lock, self.con:
            self.con.execute("INSERT OR REPLACE INTO frames VALUES(?,?,?)", (kind, t or time.time(), blob))

    def frame_at(self, kind: str, t: float, within_s: float) -> tuple[float, object] | None:
        with self.lock:
            r = self.con.execute("SELECT t, data FROM frames WHERE kind=? AND t<=? ORDER BY t DESC LIMIT 1", (kind, t)).fetchone()
        if not r or t - r[0] > within_s:
            return None
        return r[0], json.loads(zlib.decompress(r[1]))

    def frame_times(self, kind: str, since: float) -> list[float]:
        with self.lock:
            return [r[0] for r in self.con.execute("SELECT t FROM frames WHERE kind=? AND t>=? ORDER BY t", (kind, since))]

    def save_look(self, key: str, sit: str, data: dict) -> None:
        with self.lock, self.con:
            self.con.execute("INSERT OR REPLACE INTO looks VALUES(?,?,?,?)", (key, sit, time.time(), json.dumps(data)))

    def looks(self, sit: str) -> list[dict]:
        with self.lock:
            rows = self.con.execute("SELECT data FROM looks WHERE sit=? ORDER BY t DESC", (sit,)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def get(self, k: str, default=None):
        with self.lock:
            r = self.con.execute("SELECT v FROM state WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else default

    def put(self, k: str, v: object) -> None:
        with self.lock, self.con:
            self.con.execute("INSERT OR REPLACE INTO state VALUES(?,?)", (k, json.dumps(v)))

    def prune(self) -> None:
        t = time.time()
        with self.lock, self.con:
            self.con.execute("DELETE FROM signals WHERE t < ?", (t - KEEP_DAYS["signals"] * 86400,))
            for k in ("situations", "movers", "ais"):
                self.con.execute("DELETE FROM frames WHERE kind=? AND t < ?", (k, t - KEEP_DAYS[k] * 86400))
            self.con.execute("DELETE FROM looks WHERE t < ?", (t - 45 * 86400,))

    def close(self) -> None:
        with self.lock:
            self.con.close()


def days_ago(d: float) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=d)
