"""Black box: everything Oracle knew, and the moment it knew it.

Looking back, it is easy to believe the signs were obvious. This record makes that checkable. Each
entry holds two clocks: when a thing happened, and when Oracle first received it. Asking for the
world "as of" a moment returns only what had arrived by then, in the version it had then, so a
test on the past cannot peek at the future.

Entries are append-only and chained: each one's fingerprint covers the one before, so an edit,
a deletion or a reordering anywhere breaks every fingerprint after it. The chain alone cannot stop
the owner from rebuilding all of it, so ``anchor`` can (only when asked) have the newest
fingerprint timestamped by the free, public OpenTimestamps service. Only that hash leaves.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import zlib
from collections.abc import Iterable, Iterator
from pathlib import Path

from ..config import CACHE_DIR
from .model import Signal

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries(
  seq INTEGER PRIMARY KEY, ref TEXT NOT NULL, rev INTEGER NOT NULL, kind TEXT NOT NULL, source TEXT NOT NULL,
  event_ms INTEGER NOT NULL, known_ms INTEGER NOT NULL, data BLOB NOT NULL, link TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS e_ref ON entries(ref, seq);
CREATE INDEX IF NOT EXISTS e_known ON entries(known_ms);
CREATE TRIGGER IF NOT EXISTS no_edit BEFORE UPDATE ON entries BEGIN SELECT RAISE(ABORT, 'the black box is append-only'); END;
CREATE TRIGGER IF NOT EXISTS no_drop BEFORE DELETE ON entries BEGIN SELECT RAISE(ABORT, 'the black box is append-only'); END;
"""
GENESIS = "0" * 64
CALENDARS = ("https://a.pool.opentimestamps.org/digest", "https://b.pool.opentimestamps.org/digest")
OTS_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94\x01\x08"


def canon(x: object) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _link(prev: str, ref: str, rev: int, kind: str, source: str, event_ms: int, known_ms: int, body: str) -> str:
    return hashlib.sha256(canon([prev, ref, rev, kind, source, event_ms, known_ms, body]).encode()).hexdigest()


class BlackBox:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or os.environ.get("ORACLE_BLACKBOX") or CACHE_DIR / "blackbox.db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.con = sqlite3.connect(self.path, check_same_thread=False, timeout=30, isolation_level=None)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(SCHEMA)

    # ---------------------------------------------------------------- writing

    def add(self, items: Iterable[tuple[str, str, str, float, dict]], known: float | None = None) -> int:
        """Record (ref, kind, source, event time, payload) if new or changed. Returns how many were written.

        ``known`` is for tests; live code never passes it, because back-dating is what this exists to prevent.
        """
        n = 0
        with self.lock:
            self.con.execute("BEGIN IMMEDIATE")  # another process may share the file: read the tail under the lock
            try:
                seq, last_ms, prev = self.con.execute(
                    "SELECT seq, known_ms, link FROM entries ORDER BY seq DESC LIMIT 1"
                ).fetchone() or (0, 0, GENESIS)
                # a clock set back must not make later knowledge look earlier
                ms = max(int((time.time() if known is None else known) * 1000), last_ms)
                for ref, kind, source, event, data in items:
                    body = canon(data)
                    old = self.con.execute(
                        "SELECT rev, data FROM entries WHERE ref=? ORDER BY seq DESC LIMIT 1", (ref,)
                    ).fetchone()
                    if old and zlib.decompress(old[1]).decode() == body:
                        continue
                    seq, rev = seq + 1, old[0] + 1 if old else 0
                    row = (ref, rev, kind, source, int(event * 1000), ms)
                    prev = _link(prev, *row, body)
                    self.con.execute(
                        "INSERT INTO entries VALUES(?,?,?,?,?,?,?,?,?)", (seq, *row, zlib.compress(body.encode()), prev)
                    )
                    n += 1
                self.con.execute("COMMIT")
            except BaseException:
                self.con.execute("ROLLBACK")
                raise
        return n

    def add_signals(self, sigs: list[Signal]) -> int:
        return self.add((f"signal:{s.id}", f"signal.{s.layer}", s.source, s.time.timestamp(), s.to_dict()) for s in sigs)

    # ---------------------------------------------------------------- reading

    @staticmethod
    def _row(r: tuple) -> dict:
        keys = ("seq", "ref", "rev", "kind", "source", "event_ms", "known_ms")
        return {**dict(zip(keys, r[:7], strict=True)), "data": json.loads(zlib.decompress(r[7])), "link": r[8]}

    def entries(self, after: int = 0, known_by: float | None = None, kind: str = "") -> Iterator[dict]:
        """In the order they arrived."""
        end = int(known_by * 1000) if known_by is not None else 1 << 62
        while True:
            with self.lock:
                rows = self.con.execute(
                    "SELECT * FROM entries WHERE seq>? AND known_ms<=? AND kind GLOB ? ORDER BY seq LIMIT 1000",
                    (after, end, kind + "*"),
                ).fetchall()
            if not rows:
                return
            yield from map(self._row, rows)
            after = rows[-1][0]

    def as_of(self, t: float, since: float | None = None, kind: str = "") -> list[dict]:
        """The world as it was known at ``t``: the newest version of each thing that had arrived by then."""
        with self.lock:
            rows = self.con.execute(
                "SELECT e.* FROM entries e JOIN (SELECT ref, MAX(seq) m FROM entries WHERE known_ms<=? GROUP BY ref) x ON e.seq=x.m "
                "WHERE e.event_ms>=? AND e.kind GLOB ? ORDER BY e.seq",
                (int(t * 1000), int((since if since is not None else 0) * 1000), kind + "*"),
            ).fetchall()
        return [self._row(r) for r in rows]

    def head(self) -> dict:
        with self.lock:
            r = self.con.execute("SELECT seq, known_ms, link FROM entries ORDER BY seq DESC LIMIT 1").fetchone()
            first = self.con.execute("SELECT MIN(known_ms) FROM entries").fetchone()[0]
        return {"entries": r[0] if r else 0, "from_ms": first, "to_ms": r[1] if r else None, "head": r[2] if r else GENESIS}

    def verify(self) -> dict:
        """Recompute every fingerprint. ``ok`` is False with the first bad entry if anything was changed."""
        prev, want, last = GENESIS, 1, 0
        with self.lock:
            rows = self.con.execute("SELECT * FROM entries ORDER BY seq")
            for r in rows:
                try:
                    body = zlib.decompress(r[7]).decode()
                except (zlib.error, UnicodeDecodeError):
                    body = ""
                if r[0] != want or r[6] < last or _link(prev, *r[1:7], body) != r[8]:
                    return {"ok": False, "broken_at": r[0], "checked": want - 1}
                prev, last, want = r[8], r[6], want + 1
        return {"ok": True, "checked": want - 1, "head": prev}

    # ---------------------------------------------------------------- taking it elsewhere

    def export(self, out: Path | str, after: int = 0, kind: str = "") -> dict:
        """JSON lines for any point-in-time event store: stable ids, two clocks in UTC milliseconds, revisions linked."""
        n, last, future = 0, after, 0
        with open(out, "w", encoding="utf-8") as f:
            for e in self.entries(after, kind=kind):
                src = e["event_ms"]
                if src > e["known_ms"]:  # an announced launch, a forecast's end date: known before it happens
                    src, future = e["known_ms"], future + 1
                rec = {
                    "event_id": f"oracle:{e['ref']}:{e['rev']}",
                    "event_type": f"oracle.{e['kind']}",
                    "source": f"oracle/{e['source']}",
                    "source_timestamp_ms": max(src, 0),
                    "received_timestamp_ms": e["known_ms"],
                    "payload": {**e["data"], "oracle_seq": e["seq"], "oracle_link": e["link"], "event_ms": e["event_ms"]},
                }
                if e["rev"]:
                    rec["revision_of"] = f"oracle:{e['ref']}:{e['rev'] - 1}"
                f.write(canon(rec) + "\n")
                n, last = n + 1, e["seq"]
        return {"written": n, "next_after": last, "dated_ahead": future, "file": str(out)}

    def anchor(self, folder: Path | str | None = None) -> dict:
        """Have a public calendar witness the newest fingerprint. Sends one 32-byte hash, nothing else."""
        import httpx

        h = self.head()
        d = Path(folder or self.path.parent / "anchors")
        d.mkdir(parents=True, exist_ok=True)
        text = d / f"blackbox-{h['entries']}.txt"
        text.write_text(f"entries {h['entries']}\nhead {h['head']}\n")
        digest = hashlib.sha256(text.read_bytes()).digest()
        err = "no calendar answered"
        for url in CALENDARS:
            try:
                r = httpx.post(url, content=digest, headers={"Accept": "application/vnd.opentimestamps.v1"}, timeout=20)
                r.raise_for_status()
            except httpx.HTTPError as e:
                err = f"{type(e).__name__}"
                continue
            proof = text.with_suffix(".txt.ots")
            proof.write_bytes(OTS_MAGIC + digest + r.content)
            return {**h, "file": str(text), "proof": str(proof), "by": url}
        raise RuntimeError(f"could not anchor: {err}")

    def close(self) -> None:
        with self.lock:
            self.con.close()
