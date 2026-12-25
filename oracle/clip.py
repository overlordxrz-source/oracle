"""Clip checker: could this video or photo have been taken where and when they say?

Every test asks one narrow question and answers fits, contradicts, or can't tell:

  file      what the file itself says: recording time and position, when it still carries them
  reuse     whether Oracle was shown the same footage before, perhaps with another story
  light     day, dusk or night at the claimed place and time, against the light in the picture
  weather   what the weather records say, against the sky in the picture
  shadow    the sun's height from a pole and its shadow, once you mark them
  skyline   the hills on the horizon against real terrain (``oracle.skyline``)
  ground    newest sharp imagery of the place, and what satellites saw change around that day

"Nothing contradicts the claim" is the best a clip can get here. It is never "verified": that
takes a person looking at landmarks. This is for events and places. It doesn't look at faces
and isn't for finding anyone.
"""

from __future__ import annotations

import json
import math
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageOps

from .config import CACHE_DIR, USER_AGENT
from .http import log

UTC = timezone.utc
SEEN = CACHE_DIR / "clips.json"
VIDEO = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".3gp"}
SAME_BITS = 10  # of 64: the same picture, re-encoded, resized or with a caption


@dataclass
class Check:
    name: str
    status: str  # fits | contradicts | unclear | note
    text: str
    data: dict = field(default_factory=dict)


@dataclass
class Report:
    checks: list[Check]
    lat: float | None
    lon: float | None
    when: datetime | None
    n_frames: int = 1

    @property
    def verdict(self) -> str:
        bad = [c.name for c in self.checks if c.status == "contradicts"]
        good = [c.name for c in self.checks if c.status == "fits"]
        if bad:
            return f"Doesn't add up: {_list(bad)} contradict{'s' * (len(bad) == 1)} the claim."
        if len(good) >= 2:
            return f"Nothing contradicts the claim, but nothing proves the place either ({_list(good)} fit, and would in many places)."
        return "Not enough to go on. Nothing here confirms or contradicts the claim."

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "lat": self.lat, "lon": self.lon, "when": self.when.isoformat() if self.when else None,
                "frames": self.n_frames, "checks": [asdict(c) for c in self.checks]}  # fmt: skip


def _list(x: list[str]) -> str:
    return x[0] if len(x) == 1 else ", ".join(x[:-1]) + " and " + x[-1]


# --------------------------------------------------------------------------- reading the file


def frames(path: Path, n: int = 8) -> list[Image.Image]:
    """A photo, or ``n`` frames spread over a video."""
    if path.suffix.lower() not in VIDEO:
        return [ImageOps.exif_transpose(Image.open(path)).convert("RGB")]
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("reading video needs OpenCV: pip install opencv-python-headless") from exc
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    try:
        for i in np.linspace(0, max(total - 2, 0), n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                out.append(Image.fromarray(f[..., ::-1]))
    finally:
        cap.release()
    if not out:
        raise ValueError("couldn't read any picture from this video")
    return out


def metadata(path: Path) -> dict:
    """Recording time and position from EXIF or MP4/MOV headers: {time, lat, lon, device}."""
    if path.suffix.lower() in VIDEO:
        return _mp4(path)
    out: dict = {}
    ex = Image.open(path).getexif()
    if not ex:
        return out
    sub, gps = ex.get_ifd(0x8769), ex.get_ifd(0x8825)
    if t := sub.get(0x9003) or ex.get(0x0132):
        out["time_local"] = str(t)
        off = sub.get(0x9011)
        try:
            d = datetime.strptime(str(t)[:19], "%Y:%m:%d %H:%M:%S")
            if off:
                out["time"] = datetime.fromisoformat(d.isoformat() + str(off)).astimezone(UTC)
            out["time_naive"] = d
        except ValueError:
            pass
    dev = " ".join(str(ex.get(k) or "").strip() for k in (0x010F, 0x0110)).strip()
    if dev:
        out["device"] = dev
    try:
        deg = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        la, lo = deg(gps[2]) * (-1 if gps[1] == "S" else 1), deg(gps[4]) * (-1 if gps[3] == "W" else 1)
        if abs(la) <= 90 and abs(lo) <= 180 and (la or lo):
            out["lat"], out["lon"] = la, lo
    except (KeyError, TypeError, ZeroDivisionError, IndexError, ValueError):
        pass
    return out


def _atoms(b: bytes, lo: int, hi: int):
    while lo + 8 <= hi:
        size, kind = struct.unpack(">I4s", b[lo : lo + 8])
        head = 8
        if size == 1:
            size, head = struct.unpack(">Q", b[lo + 8 : lo + 16])[0], 16
        elif size == 0:
            size = hi - lo
        if size < head:
            return
        yield kind, lo + head, min(lo + size, hi)
        lo += size


def _mp4(path: Path) -> dict:
    """Walk an MP4/MOV: movie header time, and Apple's or Android's location tags."""
    import re

    out: dict = {}
    with path.open("rb") as f:
        size, pos, moov = path.stat().st_size, 0, b""
        while pos + 8 <= size:  # top-level atoms only, without loading the film
            f.seek(pos)
            h = f.read(16)
            n, kind = struct.unpack(">I4s", h[:8])
            if n == 1 and len(h) == 16:
                n = struct.unpack(">Q", h[8:16])[0]
            elif n == 0:
                n = size - pos
            if n < 8:
                break
            if kind == b"moov" and n < 80_000_000:
                f.seek(pos)
                moov = f.read(n)
                break
            pos += n
    if not moov:
        return out
    for kind, a, _ in _atoms(moov, 8, len(moov)):
        if kind == b"mvhd":
            secs = struct.unpack(">Q", moov[a + 4 : a + 12])[0] if moov[a] == 1 else struct.unpack(">I", moov[a + 4 : a + 8])[0]
            t = datetime(1904, 1, 1, tzinfo=UTC) + timedelta(seconds=secs)
            if t.year >= 2000:
                out["time"] = t
    m = re.search(rb"([+-]\d{2}\.\d{3,8})([+-]\d{3}\.\d{3,8})", moov)  # ISO 6709
    if m:
        out["lat"], out["lon"] = float(m[1]), float(m[2])
    m = re.search(rb"20\d\d-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d{4}", moov)  # Apple's own creation date, with zone
    if m:
        s = m[0].decode()
        out["time"] = datetime.fromisoformat(s[:-2] + ":" + s[-2:]).astimezone(UTC)
    return out


def check_file(path: Path, lat, lon, when) -> Check:
    from .gazetteer import distance_km

    m = metadata(path)
    said, status = [], "unclear"
    if "lat" in m:
        said.append(f"it was recorded at {m['lat']:.4f}, {m['lon']:.4f}")
        if lat is not None:
            km = distance_km(lat, lon, m["lat"], m["lon"])
            status = "fits" if km <= 3 else "contradicts" if km > 25 else "unclear"
            said[-1] += f", {km:.1f} km from the claimed place"
    if t := m.get("time"):
        said.append(f"at {t:%d %b %Y %H:%M} UTC")
        if when:
            h = (t - when).total_seconds() / 3600
            if h < -26:
                status = "contradicts"
                said[-1] += f", {_span(-h)} before the claimed time"
            elif abs(h) > 26:
                # Downloads and edits stamp a later date, which proves nothing.
                said[-1] += " (later than claimed, which re-saving also causes)"
    elif "time_local" in m:
        said.append(f"on {m['time_local']} by the camera's clock")
        d = m.get("time_naive")
        if d and when and (when.replace(tzinfo=None) - d) > timedelta(hours=40):
            status = "contradicts"
            said[-1] += ", before the claimed time"
    if not said:
        return Check("file", "unclear", "The file carries no recording time or position. Social networks strip them, so that means nothing.")
    if m.get("device"):
        said.append(f"with a {m['device']}")
    return Check("file", status, "The file says " + ", ".join(said) + ". Such tags are easy to forge.", {k: str(v) for k, v in m.items()})


def _span(h: float) -> str:
    return f"{h:.0f} hours" if h < 72 else f"{h / 24:.0f} days" if h < 24 * 90 else f"{h / 24 / 30.4:.0f} months"


# --------------------------------------------------------------------------- seen before?


def phash(im: Image.Image) -> int:
    """64-bit perceptual hash (DCT), stable under re-encoding and resizing."""
    from scipy.fft import dctn

    a = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), float)
    d = dctn(a, norm="ortho")[:8, :8].ravel()
    bits = d > np.median(d[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def check_reuse(fs: list[Image.Image], claim: dict) -> Check:
    """Compare with every clip checked here before, then remember this one."""
    old = json.loads(SEEN.read_text()) if SEEN.exists() else []
    mine = [phash(f) for f in fs if np.asarray(f.convert("L").resize((32, 32)), float).std() > 12]
    hits = []
    for c in old:
        near = [min((bin(h ^ int(x)).count("1") for x in c["hashes"]), default=64) for h in mine]
        if near and sum(n <= SAME_BITS for n in near) >= max(1, len(near) // 3):
            hits.append(c)
    same_claim = lambda c: all(c["claim"].get(k) == claim.get(k) for k in ("lat", "lon", "when"))
    if mine and not any(same_claim(c) for c in hits):
        old.append({"hashes": [str(h) for h in mine], "claim": claim, "at": datetime.now(UTC).isoformat(timespec="minutes")})
        SEEN.parent.mkdir(parents=True, exist_ok=True)
        SEEN.write_text(json.dumps(old[-2000:]))
    tail = "Oracle can't search the web by picture for free; try Google Lens, Yandex or TinEye with a frame."
    other = [c for c in hits if not same_claim(c)]
    if other:
        c = other[0]["claim"]
        place = f"{c['lat']:.2f}, {c['lon']:.2f}" if c.get("lat") is not None else "no place given"
        return Check("reuse", "contradicts", f"The same footage was checked here before with another story ({place}, {c.get('when') or 'no date'}). One of the two is wrong.", {"earlier": other[0]})
    return Check("reuse", "unclear", f"New to this Oracle, compared with {len(old) - 1 if mine else len(old)} earlier clips. {tail}")


# --------------------------------------------------------------------------- light and weather


def sun(lat: float, lon: float, t: datetime) -> tuple[float, float]:
    """(elevation, azimuth) of the sun in degrees, good to about 0.02 degrees plus refraction."""
    d = (t.astimezone(UTC) - datetime(2000, 1, 1, 12, tzinfo=UTC)).total_seconds() / 86400
    g, q = math.radians((357.529 + 0.98560028 * d) % 360), (280.459 + 0.98564736 * d) % 360
    lam = math.radians(q + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    e = math.radians(23.439 - 0.00000036 * d)
    ra = math.atan2(math.cos(e) * math.sin(lam), math.cos(lam))
    dec = math.asin(math.sin(e) * math.sin(lam))
    ha = math.radians((280.46061837 + 360.98564736629 * d + lon) % 360) - ra
    la = math.radians(lat)
    el = math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha))
    az = math.atan2(-math.sin(ha), math.tan(dec) * math.cos(la) - math.sin(la) * math.cos(ha))
    return math.degrees(el), math.degrees(az) % 360


def light(fs: list[Image.Image], skies: list[np.ndarray] | None = None) -> dict:
    """How bright the pictures are, and what the sky looks like where there is one."""
    lum, blue, grey, seen = [], [], [], 0.0
    for i, f in enumerate(fs):
        a = np.asarray(f.convert("RGB").resize((160, 160)), float) / 255
        lum.append(float(np.median(a.mean(2))))
        if skies is not None:
            m = np.asarray(Image.fromarray(skies[i]).resize((160, 160)))
            seen = max(seen, float(m.mean()))
            if m.mean() > 0.06:
                s = a[m]
                lum[-1] = float(np.median(s.mean(1)))
                blue.append(float(((s[:, 2] - s[:, 0]) > 0.10).mean()))
                grey.append(float((np.abs(s[:, 2] - s[:, 0]) < 0.06).mean()))
    return {"brightness": round(float(np.median(lum)), 3), "sky_share": round(seen, 2),
            "blue": round(float(np.mean(blue)), 2) if blue else None, "grey": round(float(np.mean(grey)), 2) if grey else None}  # fmt: skip


def check_light(lt: dict, lat: float, lon: float, when: datetime, exact: bool) -> Check:
    if not exact:
        return Check("light", "unclear", "Give a time of day, not just a date, and the light can be checked.")
    el, az = sun(lat, lon, when)
    phase = "daylight" if el > 0 else "twilight" if el > -8 else "night"
    b = lt["brightness"]
    info = {"sun_elevation": round(el, 1), "sun_azimuth": round(az), **lt}
    where = f"At the claimed time the sun was {abs(el):.0f} degrees {'above' if el > 0 else 'below'} the horizon ({phase})"
    if lt["sky_share"] < 0.06:
        return Check("light", "unclear", f"{where}, but the picture shows no sky, and indoor or street light proves nothing.", info)
    if el < -10 and b > 0.45:
        return Check("light", "contradicts", f"{where}, yet the sky in the picture is bright.", info)
    if el > 8 and b < 0.10:
        return Check("light", "contradicts", f"{where}, yet the sky in the picture is black.", info)
    if (el > 5 and b > 0.3) or (el < -10 and b < 0.2):
        return Check("light", "fits", f"{where}, and the sky in the picture agrees.", info)
    return Check("light", "unclear", f"{where}. The sky's brightness fits several times of day.", info)


def weather(lat: float, lon: float, when: datetime) -> dict | None:
    """Hourly weather at a place and time (Open-Meteo; reanalysis for the past)."""
    old = datetime.now(UTC) - when > timedelta(days=60)
    url = "https://archive-api.open-meteo.com/v1/archive" if old else "https://api.open-meteo.com/v1/forecast"
    keys = "temperature_2m,precipitation,snowfall,snow_depth,cloud_cover,cloud_cover_low,wind_speed_10m,wind_direction_10m"
    r = httpx.get(url, timeout=30, headers={"User-Agent": USER_AGENT}, params={
        "latitude": round(lat, 3), "longitude": round(lon, 3), "start_date": when.strftime("%Y-%m-%d"), "end_date": when.strftime("%Y-%m-%d"),
        "hourly": keys, "timezone": "UTC"})  # fmt: skip
    if r.status_code == 400:  # outside the years on record
        return None
    r.raise_for_status()
    h = r.json().get("hourly") or {}
    if not h.get("time") or h["temperature_2m"][when.hour] is None:
        return None
    out = {k: h[k][when.hour] for k in keys.split(",")}
    out["day"] = {k: h[k] for k in ("cloud_cover", "precipitation", "snowfall")}
    return out


def check_weather(lt: dict, lat: float, lon: float, when: datetime, exact: bool) -> Check:
    try:
        w = weather(lat, lon, when)
    except httpx.HTTPError as exc:
        return Check("weather", "unclear", f"The weather archive didn't answer ({type(exc).__name__}).")
    if w is None:
        return Check("weather", "unclear", "No weather record for that place and time.")
    if not exact:
        c = [x for x in w["day"]["cloud_cover"] if x is not None]
        rain = sum(x or 0 for x in w["day"]["precipitation"])
        return Check("weather", "note", f"That day: cloud cover {min(c)} to {max(c)}%, {rain:.1f} mm of rain, {w['temperature_2m']:.0f} C around {when.hour}:00 UTC. Compare with the picture.", w)
    txt = f"Records say {w['cloud_cover']}% cloud, {w['precipitation'] or 0:.1f} mm rain that hour, {w['temperature_2m']:.0f} C, wind {w['wind_speed_10m']:.0f} km/h from {_comp(w['wind_direction_10m'])}"
    if (w.get("snow_depth") or 0) > 0.05:
        txt += f", {w['snow_depth'] * 100:.0f} cm of snow on the ground"
    hours = w["day"]["cloud_cover"][max(when.hour - 2, 0) : when.hour + 3]
    lo, hi = min(hours), max(hours)
    if lt["blue"] is None or sun(lat, lon, when)[0] < 5:
        return Check("weather", "note", txt + ". Compare with what the picture shows.", w)
    if lt["blue"] > 0.7 and lo >= 97 and (w.get("cloud_cover_low") or 0) >= 90:
        return Check("weather", "contradicts", f"{txt}, solid low cloud for hours, yet the picture shows a clear blue sky.", w)
    if lt["blue"] < 0.05 and (lt["grey"] or 0) > 0.8 and hi <= 5:
        return Check("weather", "contradicts", f"{txt}, a clear sky for hours, yet the picture shows an overcast one (haze or smoke can do that too).", w)
    if (lt["blue"] > 0.6 and hi < 60) or (lt["blue"] < 0.1 and (lt["grey"] or 0) > 0.7 and lo > 70):
        return Check("weather", "fits", f"{txt}, which matches the sky in the picture.", w)
    return Check("weather", "unclear", f"{txt}. The sky in the picture doesn't settle it.", w)


def _comp(az: float) -> str:
    from .skyline import compass

    return "the " + compass(az)


# --------------------------------------------------------------------------- shadows


def check_shadow(ratio: float, lat: float, lon: float, when: datetime, exact: bool) -> Check:
    """``ratio`` = shadow length / object height, measured on flat ground."""
    el = math.degrees(math.atan2(1.0, ratio))
    day = when.replace(hour=0, minute=0, second=0, microsecond=0)
    # Half a day either side covers the whole local day in any time zone.
    noon = day + timedelta(hours=12 - lon / 15)
    ts = [noon + timedelta(minutes=5 * i) for i in range(-144, 144)]
    e = np.array([sun(lat, lon, t)[0] for t in ts])
    tol = 4.0
    ok = np.abs(e - el) <= tol
    spans = []
    for i in np.flatnonzero(ok):
        if spans and i - spans[-1][1] <= 1:
            spans[-1][1] = int(i)
        else:
            spans.append([int(i), int(i)])
    times = " or ".join(f"{ts[a]:%H:%M} to {ts[b]:%H:%M}" for a, b in spans)
    info = {"sun_elevation_from_shadow": round(el, 1), "highest_that_day": round(float(e.max()), 1), "times_utc": times}
    base = f"The shadow puts the sun about {el:.0f} degrees high"
    if not spans:
        return Check("shadow", "contradicts", f"{base}. On that day it never got above {e.max():.0f} degrees there.", info)
    if exact:
        now = sun(lat, lon, when)[0]
        if abs(now - el) <= tol + 1:
            return Check("shadow", "fits", f"{base}; at the claimed time it was {now:.0f}. That also fits {times} UTC.", info)
        if abs(now - el) > 12:
            return Check("shadow", "contradicts", f"{base}; at the claimed time it was {now:.0f}. The shadow fits {times} UTC instead.", info)
        return Check("shadow", "unclear", f"{base}; at the claimed time it was {now:.0f}, too close to call by eye.", info)
    return Check("shadow", "note", f"{base}: that day, {times} UTC.", info)


# --------------------------------------------------------------------------- all together


def check(path: str | Path, lat: float | None = None, lon: float | None = None, when: datetime | None = None, exact: bool = True,
          shadow: float | None = None, terrain: bool = True) -> Report:  # fmt: skip
    path = Path(path)
    fs = frames(path)
    when = when.astimezone(UTC) if when else None
    claim = {"lat": lat, "lon": lon, "when": when.isoformat() if when else None}
    out = [check_file(path, lat, lon, when), check_reuse(fs, claim)]
    skies = None
    if lat is not None:
        try:
            from .skyline import sky

            skies = [sky(f) for f in fs]
        except (RuntimeError, httpx.HTTPError) as exc:
            log(f"  sky model unavailable: {exc}")
    with ThreadPoolExecutor(3) as pool:
        jobs = []
        if lat is not None and when is not None:
            lt = light(fs, skies)
            jobs += [("light", pool.submit(check_light, lt, lat, lon, when, exact)), ("weather", pool.submit(check_weather, lt, lat, lon, when, exact))]
            if shadow:
                jobs.append(("shadow", pool.submit(check_shadow, shadow, lat, lon, when, exact)))
        if lat is not None and skies is not None and terrain:
            jobs.append(("skyline", pool.submit(check_skyline, fs, skies, lat, lon)))
        for name, j in jobs:
            try:
                out.append(j.result())
            except Exception as exc:  # noqa: BLE001 - one broken test must not cost the others
                log(f"  clip check, {name}: {type(exc).__name__}: {exc}")
                out.append(Check(name, "unclear", "The service this test needs is busy or unreachable; try again later." if isinstance(exc, httpx.HTTPError) else "This test couldn't run."))
    return Report(out, lat, lon, when, len(fs))


def check_skyline(fs: list[Image.Image], skies: list[np.ndarray], lat: float, lon: float) -> Check:
    from . import skyline

    rs = [skyline.ridge_of(m) for m in skies]
    best = max(range(len(rs)), key=lambda i: rs[i].share * min(rs[i].relief, 0.03))
    v = skyline.check_ridge(rs[best], lat, lon)
    info: dict = {"frame": best}
    if v.fit:
        info |= {"azimuth": round(v.fit.azimuth, 1), "fov": round(v.fit.fov), "explained": round(v.fit.r2, 3)}
        info["line"], info["terrain"] = skyline.overlay(v)
    return Check("skyline", v.status, v.text, info)


def thumb(path: Path, width: int = 720) -> str:
    """The frame shown next to the verdict, as a data URL."""
    import base64
    import io

    fs = frames(path)
    f = fs[len(fs) // 2]
    f = f.resize((width, max(1, round(f.height * width / f.width))))
    b = io.BytesIO()
    f.save(b, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
