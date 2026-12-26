"""YOLO on the open aerial photos of Europe's mapping agencies.

France, Spain, Switzerland, Austria and the Netherlands publish photos of 8-30 cm a pixel under open
licences that allow reuse with credit. Oracle reads one small square of tiles into memory, searches it,
and keeps only what it found, never the photo. Japan's terms are narrower, so that layer stays view-only.
"""

from __future__ import annotations

import io
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
from affine import Affine
from PIL import Image
from rasterio.warp import Resampling, reproject

from ..config import USER_AGENT
from ..geo import AOI
from ..imagery import WEB_MERCATOR, Grid, NoData, mercator_tile_bounds
from ..models import Scene
from ..observations import OTHER, Observation

OPEN = {"ortho-fr", "ortho-es", "ortho-ch", "ortho-at", "ortho-nl"}
FINEST_M = 0.5  # YOLO looks at 0.75 m, so sharper tiles would only cost downloads
MAX_TILES = 400


def tile_range(aoi: AOI, max_zoom: int) -> tuple[int, int, int, int, int]:
    """(zoom, x0, y0, x1, y1) of the tiles that cover ``aoi`` at about half a metre a pixel."""
    lat = aoi.center[0]
    z = min(max(math.ceil(math.log2(156543.034 * math.cos(math.radians(lat)) / FINEST_M)), 1), max_zoom)
    w, s, e, n = aoi.bbox
    f = lambda la: (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * 2**z
    return z, int((w + 180) / 360 * 2**z), int(f(n)), int((e + 180) / 360 * 2**z), int(f(s))


def photo(tpl: str, aoi: AOI, max_zoom: int) -> tuple[np.ndarray, Affine]:
    """RGBA in Web Mercator and its position."""
    z, x0, y0, x1, y1 = tile_range(aoi, max_zoom)
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    if nx * ny > MAX_TILES:
        raise ValueError(f"{nx * ny} tiles is more than one look needs")
    out = np.zeros((ny * 256, nx * 256, 4), np.uint8)

    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=20, follow_redirects=True) as c, ThreadPoolExecutor(8) as ex:

        def one(t: tuple[int, int]) -> None:
            x, y = t
            try:
                r = c.get(tpl.format(z=z, x=x, y=y))
                im = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGBA").resize((256, 256))) if r.status_code == 200 else None
            except (httpx.HTTPError, OSError):
                return
            if im is not None:
                out[(y - y0) * 256 : (y - y0 + 1) * 256, (x - x0) * 256 : (x - x0 + 1) * 256] = im

        list(ex.map(one, [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]))
    if not out[..., 3].any():
        raise NoData("no photo tiles here")
    w, _, e, n = mercator_tile_bounds(x0, y0, z)
    res = (e - w) / 256
    return out, Affine(res, 0, w, 0, -res, n)


class Blurred(ValueError):
    """The agency pixelated this place in its own photo, as France does with military sites."""


def blurred(rgba: np.ndarray) -> bool:
    """Big flat blocks with hard edges. Share of straight edges with nothing but flatness on both sides:
    0.29-0.54 at Toulon, Brest and Ile Longue; 0.005-0.062 at eight ordinary ports, airports and towns."""
    g = rgba[..., :3].astype(np.int16).sum(2)
    clean = edges = 0
    for d in (np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0)).T):
        mid = d[:, 4:-4]
        near = np.max([d[:, 4 + k : d.shape[1] - 4 + k] for k in (-4, -3, -2, 2, 3, 4)], axis=0)
        big = mid >= 18
        run = big & np.roll(big, 1, 0) & np.roll(big, -1, 0) & np.roll(big, 2, 0)
        clean += int((run & (near <= mid / 4)).sum())
        edges += int(run.sum())
    return edges > 2000 and clean / edges > 0.15


def look(scene: Scene, aoi: AOI, on: Callable[[list[Observation], float], None] | None = None) -> list[Observation]:
    """Aircraft, ships and tanks on an open aerial photo."""
    from ..objdet import dedupe, default_scales, detect_array, trusted

    if scene.source not in OPEN:
        raise ValueError(f"{scene.source} may only be looked at")
    rgba, tr = photo(scene.render.hrefs[0], aoi, scene.extra.get("max_zoom", 18))
    if blurred(rgba):
        raise Blurred(f"{scene.attribution} pixelates this place in its own photo")
    found: list[Observation] = []
    for res, keep in default_scales(max(scene.gsd, FINEST_M), vehicles=False):
        g = Grid.for_aoi(aoi, res)
        px = np.zeros((g.height, g.width, 4), np.uint8)
        for i in range(4):
            reproject(rgba[..., i], px[..., i], src_transform=tr, src_crs=WEB_MERCATOR, dst_transform=g.transform, dst_crs=g.crs, resampling=Resampling.average)
        want = lambda o, res=res, keep=keep: trusted(o, res, keep) and o.cls != OTHER
        got = detect_array(px, g, scene_id=scene.id, source=scene.source, time=scene.datetime, on=on and (lambda new, share, want=want: on([o for o in new if want(o)], share)))
        found += [o for o in got if want(o)]
    return dedupe(found)


__all__ = ["OPEN", "Blurred", "blurred", "look", "photo", "tile_range"]
