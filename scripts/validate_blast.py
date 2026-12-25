"""Score the blast radar against the UN's own damage maps, and against quiet cities.

    pip install pyogrio
    python scripts/validate_blast.py <folder with unzipped UNOSAT .gdb files> [labels|quiet]

Labels: UNOSAT comprehensive damage assessments, points per damaged building (humdata.org):
Gaza Strip 7 January 2024, and Ukrainian cities, April 2022. A 60 m block counts as damaged
when it holds a destroyed or severely damaged building, as intact when nothing of any class is
near. AUC 0.5 is a coin flip, 1.0 is perfect.
"""

import glob
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
from pyproj import Transformer
from scipy import ndimage, stats

from oracle.blast import detect_damage
from oracle.geo import AOI

D = lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc)  # noqa: E731
GAZA = ("GazaStrip", D("2023-10-07"), D("2024-01-08"))
# name, lat, lon, radius km, (layer pattern, war starts, UN image date)
LABELLED = [
    ("Gaza City", 31.515, 34.450, 2.0, GAZA),
    ("Jabalia", 31.535, 34.495, 2.0, GAZA),
    ("Khan Yunis", 31.345, 34.305, 2.0, GAZA),
    ("Deir al-Balah", 31.420, 34.350, 2.0, GAZA),
    ("Rafah", 31.285, 34.255, 2.0, GAZA),
    ("Chernihiv", 51.505, 31.300, 3.0, ("Chernihiv_28April2022_CDA", D("2022-02-24"), D("2022-04-29"))),
    ("Irpin", 50.520, 30.240, 2.5, ("Irpin_31March2022_CDA", D("2022-02-24"), D("2022-04-20"))),
    ("Hostomel", 50.585, 30.265, 2.5, ("Hostomel_31March2022_CDA", D("2022-02-24"), D("2022-04-20"))),
]
QUIET = [
    ("Amman", 31.955, 35.925, 2.0, "2023-10-07"), ("Beersheba", 31.250, 34.795, 2.0, "2023-10-07"), ("Krakow", 50.060, 19.945, 2.0, "2022-02-24"),
    ("Alexandria", 31.200, 29.915, 2.0, "2023-10-07"), ("Izmir", 38.420, 27.140, 2.0, "2022-02-24"), ("Karachi", 24.870, 67.030, 2.0, "2024-03-01"),
    ("Lagos", 6.500, 3.360, 2.0, "2024-03-01"), ("Bogota", 4.650, -74.080, 2.0, "2024-03-01"), ("Beirut 2019", 33.9015, 35.5185, 2.0, "2019-08-04"),
    ("Mariupol 2020", 47.100, 37.540, 2.0, "2020-06-01"), ("Kharkiv 2020", 49.990, 36.230, 2.0, "2020-06-01"), ("Gaza City 2022", 31.515, 34.450, 2.0, "2022-10-07"),
]  # fmt: skip


def labels(folder: str, layer: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pyogrio
    from shapely import from_wkb, get_x, get_y

    for g in glob.glob(f"{folder}/**/*.gdb", recursive=True):
        for name, _ in pyogrio.list_layers(g):
            if layer in name:
                m, _, geo, f = pyogrio.raw.read(g, layer=name)
                cols = [i for i, k in enumerate(m["fields"]) if "Damage_Site_Cl" in k]
                v = np.stack([np.array([float(x) if x not in (None, "") else np.nan for x in f[i]]) for i in cols])
                last = np.full(v.shape[1], np.nan)  # the newest verdict on each building
                for row in v:
                    last = np.where(np.isfinite(row), row, last)
                p = from_wkb(geo)
                x, y = get_x(p), get_y(p)
                if "4326" not in str(m["crs"]) and "WGS 84" not in str(m["crs"])[:40] or np.abs(x).max() > 180:
                    x, y = Transformer.from_crs(3857, 4326, always_xy=True).transform(x, y)
                return np.asarray(x), np.asarray(y), last
    raise SystemExit(f"no layer like {layer} under {folder}")


def score(folder: str, case) -> tuple:
    name, lat, lon, r, (layer, start, until) = case
    x, y, cls = labels(folder, layer)
    b = detect_damage(AOI.from_point(lat, lon, r), start, until)
    px, py = Transformer.from_crs(4326, b.grid.crs, always_xy=True).transform(x, y)
    col, row = ~b.grid.transform @ (px, py)
    ok = (col >= 0) & (col < b.grid.width) & (row >= 0) & (row < b.grid.height)
    col, row, cls = col[ok].astype(int), row[ok].astype(int), cls[ok]
    k = 6  # 60 m blocks
    h, w = b.grid.height // k, b.grid.width // k
    cut = lambda a: a[: h * k, : w * k].reshape(h, k, w, k)  # noqa: E731
    built = cut(b.built).mean((1, 3)) > 0.5
    t = np.where(cut(b.built), cut(b.t), np.nan)
    with np.errstate(invalid="ignore"):
        t = np.nan_to_num(np.nanmax(np.nan_to_num(t, nan=-1), (1, 3)))
    hard, anyd = np.zeros((h, w), bool), np.zeros((h, w), bool)
    for c, ro, kk in zip(col // k, row // k, cls, strict=True):
        if ro < h and c < w:
            anyd[ro, c] = True
            hard[ro, c] |= kk in (1, 2)
    neg = built & ~ndimage.binary_dilation(anyd)
    pos = built & hard
    if pos.sum() < 15 or neg.sum() < 15:
        return name, None, int(pos.sum()), int(neg.sum()), b
    a = stats.mannwhitneyu(t[pos], t[neg]).statistic / (pos.sum() * neg.sum())
    flag = cut(b.mask).any((1, 3))
    return name, a, int(pos.sum()), int(neg.sum()), b, flag[pos].mean(), flag[neg].mean()


if __name__ == "__main__":
    what = sys.argv[2] if len(sys.argv) > 2 else "labels"
    if what == "labels":
        with ThreadPoolExecutor(3) as pool:
            for r in pool.map(lambda c: score(sys.argv[1], c), LABELLED):
                if r[1] is None:
                    print(f"{r[0]:14} too few blocks of one kind: {r[2]} damaged, {r[3]} intact", flush=True)
                else:
                    print(f"{r[0]:14} AUC {r[1]:.2f}  damaged blocks {r[2]:4} (flagged {r[5]:.0%})  intact {r[3]:4} (flagged {r[6]:.0%})  "
                          f"{r[4].damaged_ha:6.1f} ha, quiet dates {[round(q, 1) for q in r[4].quiet_ha]}", flush=True)  # fmt: skip
    else:
        with ThreadPoolExecutor(3) as pool:
            for (n, *_), b in zip(QUIET, pool.map(lambda c: detect_damage(AOI.from_point(c[1], c[2], c[3]), D(c[4])), QUIET), strict=True):
                print(f"{n:16} {'FALSE ALARM' if b.seen else 'quiet'}  {b.damaged_ha:6.1f} ha of {b.built_ha:.0f}, quiet dates {[round(q, 1) for q in b.quiet_ha]}", flush=True)
