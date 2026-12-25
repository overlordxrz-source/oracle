"""Read miniSEED 2, the format every public seismic archive speaks. NumPy only.

Each Steim-compressed record carries its own last sample, so a wrong decode cannot pass
silently: records that fail that check are dropped and counted.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

# (2-bit code, 2-bit sub-code) -> (how many differences, bits each); Steim 2
_S2 = {(2, 1): (1, 30), (2, 2): (2, 15), (2, 3): (3, 10), (3, 0): (5, 6), (3, 1): (6, 5), (3, 2): (7, 4)}


@dataclass
class Trace:
    id: str  # NET.STA.LOC.CHA
    start: float  # unix seconds
    rate: float  # samples per second
    data: np.ndarray  # float64; gaps are NaN


def _signed(v: np.ndarray, bits: int) -> np.ndarray:
    v = v & ((1 << bits) - 1)
    return np.where(v >> (bits - 1), v - (1 << bits), v)


def steim(raw: bytes, n: int, version: int, big: bool = True) -> np.ndarray | None:
    """Decompress one record; None if it does not reproduce its own last sample."""
    w = np.frombuffer(raw[: len(raw) // 64 * 64], ">u4" if big else "<u4").astype(np.int64).reshape(-1, 16)
    if not len(w) or n < 1:
        return None
    codes = (w[:, :1] >> (30 - 2 * np.arange(16))) & 3
    codes[:, 0] = 0
    first, last = (int(_signed(w[0, k], 32)) for k in (1, 2))
    codes[0, 1:3] = 0
    out = np.zeros((*w.shape, 7), np.int64)
    use = np.zeros(out.shape, bool)

    def put(sel: np.ndarray, k: int, bits: int) -> None:
        for q in range(k):
            out[sel, q] = _signed(w[sel] >> (bits * (k - 1 - q)), bits)
            use[sel, q] = True

    put(codes == 1, 4, 8)
    if version == 1:
        put(codes == 2, 2, 16)
        put(codes == 3, 1, 32)
    else:
        for (c, sub), (k, bits) in _S2.items():
            put((codes == c) & (w >> 30 == sub), k, bits)
    d = out[use][:n]
    if len(d) < n:
        return None
    x = first + np.cumsum(d) - d[0]
    return x if x[-1] == last else None


def _record(buf: bytes, p: int) -> tuple[str, float, float, np.ndarray | None, int]:
    head = buf[p : p + 48]
    year = struct.unpack(">H", head[20:22])[0]
    e = ">" if 1900 <= year <= 2100 else "<"
    f = struct.unpack(e + "HHBBBBHHhhBBBBiHH", head[20:48])
    yr, day, hh, mm, ss, _, frac, n, rf, rm, act, _, _, _, corr, off, blk = f
    enc, big, size = 11, True, 512
    while blk:
        kind, nxt = struct.unpack(e + "HH", buf[p + blk : p + blk + 4])
        if kind == 1000:
            enc, big, size = buf[p + blk + 4], buf[p + blk + 5] == 1, 1 << buf[p + blk + 6]
        if nxt and nxt <= blk:
            break
        blk = nxt
    rate = (rf if rf > 0 else -1 / rf) * (rm if rm > 0 else -1 / rm) if rf and rm else 0.0
    t = (np.datetime64(f"{yr:04d}-01-01") - np.datetime64("1970-01-01")).astype(int) * 86400.0
    t += (day - 1) * 86400 + hh * 3600 + mm * 60 + ss + frac / 1e4 + (0 if act & 2 else corr / 1e4)
    raw = buf[p + off : p + size]
    o = ">" if big else "<"
    if not n or not rate:
        x = None
    elif enc in (10, 11):
        x = steim(raw, n, enc - 9, big)
    elif enc in (1, 3, 4, 5):
        kind = {1: "i2", 3: "i4", 4: "f4", 5: "f8"}[enc]
        x = np.frombuffer(raw[: n * int(kind[1])], o + kind)
    else:
        x = None
    net, sta, loc, cha = (head[a:b].decode("ascii", "replace").strip() for a, b in ((18, 20), (8, 13), (13, 15), (15, 18)))
    return f"{net}.{sta}.{loc}.{cha}", t, rate, x, size


def read(buf: bytes) -> tuple[list[Trace], int]:
    """All traces in a file, joined, with gaps as NaN; and how many records were unusable."""
    parts: dict[str, list] = {}
    bad = p = 0
    while p + 64 <= len(buf):
        try:
            key, t, rate, x, size = _record(buf, p)
        except (struct.error, ValueError, IndexError):
            bad += 1
            break  # lost our place in the file: stop rather than guess
        if x is None:
            bad += bool(rate)
        else:
            parts.setdefault(key, []).append((t, rate, x))
        p += max(size, 128)
    out = []
    for key, recs in parts.items():
        recs.sort(key=lambda r: r[0])
        t0, rate = recs[0][0], recs[0][1]
        recs = [r for r in recs if abs(r[1] - rate) < 0.01 * rate]
        n = max(int(round((t - t0) * rate)) + len(x) for t, _, x in recs)
        if n > 5e7:
            bad += len(recs)
            continue
        y = np.full(n, np.nan)
        for t, _, x in recs:
            i = int(round((t - t0) * rate))
            y[i : i + len(x)] = x
        out.append(Trace(key, t0, rate, y))
    return out, bad
