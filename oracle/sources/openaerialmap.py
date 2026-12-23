"""OpenAerialMap: open drone, aircraft and satellite imagery, 2 cm to 1 m per pixel.

Run by the Humanitarian OpenStreetMap Team; anyone can contribute, so coverage is
~21,000 scattered patches, dense where volunteers mapped a disaster. Licences are open
(CC BY 4.0 and similar, CC BY-NC for released commercial satellite scenes).
"""

from __future__ import annotations

from datetime import datetime

from ..geo import AOI
from ..http import client
from ..models import Render, Scene, parse_dt
from .base import SourceInfo

API = "https://api.openaerialmap.org/meta"
SENSOR = {"uav": "drone", "aircraft": "aircraft", "satellite": "satellite", "kite": "kite", "balloon": "balloon"}


class OpenAerialMap:
    info = SourceInfo(
        key="openaerialmap",
        name="OpenAerialMap (drone, aircraft, satellite)",
        sensor="optical",
        resolution="0.02-1 m",
        coverage="scattered patches worldwide, dense in mapped disaster areas",
        revisit="one-off",
        license="CC BY 4.0 (some CC BY-NC 4.0)",
        best_gsd=0.05,
    )

    def search(self, aoi: AOI, start: datetime, end: datetime, *, max_cloud: float | None = None, limit: int = 50) -> list[Scene]:
        q = {
            "bbox": ",".join(f"{v:.6f}" for v in aoi.bbox),
            "acquisition_from": start.strftime("%Y-%m-%d"),
            "acquisition_to": end.strftime("%Y-%m-%d"),
            "gsd_to": 2,
            "limit": min(limit, 100),
            "order_by": "acquisition_end",
            "sort": "desc",
        }
        with client() as c:
            r = c.get(API, params=q)
            r.raise_for_status()
            rows = r.json().get("results") or []
        return [s for s in map(_scene, rows) if s is not None]


def _scene(d: dict) -> Scene | None:
    p = d.get("properties") or {}
    url = (d.get("uuid") or "").replace("http://", "https://")
    if not url.endswith((".tif", ".tiff")) or not d.get("acquisition_end") or not d.get("gsd"):
        return None
    # Three plain 8-bit bands or nothing: anything else needs a stretch we can't guess.
    if (p.get("bands") or 3) < 3 or p.get("dtype", "uint8") != "uint8" or not 0.005 < d["gsd"] <= 2:
        return None
    how = SENSOR.get(d.get("platform", ""), "aerial")
    who = d.get("provider") or "contributor"
    return Scene(  # the uploader's contact details in the record are deliberately not kept
        id=f"oam-{d['_id']}",
        source="openaerialmap",
        platform=how,
        sensor="optical",
        datetime=parse_dt(d["acquisition_end"]),
        gsd=round(float(d["gsd"]), 3),
        bbox=tuple(d["bbox"]),
        render=Render("rgb8", [url]),
        thumbnail=p.get("thumbnail"),
        license=p.get("license") or "CC BY 4.0",
        attribution=f"{who} / OpenAerialMap",
        extra={"title": d.get("title") or ""},
    )
