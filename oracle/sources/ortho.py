"""National orthophoto mosaics: free aerial imagery at 8-50 cm, view-only tile layers.

These are not satellite scenes: they are each country's official aerial survey
mosaic, served as Web Mercator XYZ/WMTS tiles by the national mapping agency.
Countries aren't rectangles, so one tile is asked for before a layer is offered: no
picture there, no scene. France, Spain and Switzerland also say when a spot was flown,
and that is the date shown. The others don't, and are marked undated, never "today".
The web console streams the tiles straight from the provider with attribution;
Oracle does not download or cache them.
"""

from __future__ import annotations

import functools
import io
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
from PIL import Image

from ..geo import AOI, lonlat_to_tile
from ..http import client
from ..models import Render, Scene
from .base import SourceInfo

Box = tuple[float, float, float, float]  # west, south, east, north


@dataclass(frozen=True)
class OrthoLayer:
    key: str
    name: str
    platform: str
    gsd: float
    boxes: tuple[Box, ...]
    url: str  # {z}/{x}/{y} XYZ template
    max_zoom: int
    coverage: str
    revisit: str
    license: str
    attribution: str
    info_url: str

    def covers(self, lat: float, lon: float) -> bool:
        return any(w <= lon <= e and s <= lat <= n for w, s, e, n in self.boxes)


# Tile matrix note: the WMTS providers below use the standard Web Mercator pyramid
# (PM / GoogleMapsCompatible / EPSG:3857), whose tile indices are exactly XYZ {z}/{x}/{y}.
LAYERS: tuple[OrthoLayer, ...] = (
    OrthoLayer(
        key="ortho-fr",
        name="France orthophoto (IGN BD ORTHO 20 cm, view-only)",
        platform="Aerial orthophoto",
        gsd=0.2,
        boxes=((-5.6, 41.0, 10.0, 51.6),),
        url="https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=ORTHOIMAGERY.ORTHOPHOTOS"
        "&STYLE=normal&TILEMATRIXSET=PM&FORMAT=image/jpeg&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}",
        max_zoom=19,
        coverage="metropolitan France",
        revisit="updated by survey, roughly every 3 years",
        license="Licence Ouverte / Etalab 2.0 (view with attribution)",
        attribution="IGN / Géoplateforme",
        info_url="https://geoservices.ign.fr/services-web-experts-ortho",
    ),
    OrthoLayer(
        key="ortho-es",
        name="Spain PNOA Máxima Actualidad 25 cm (IGN, view-only)",
        platform="Aerial orthophoto",
        gsd=0.25,
        boxes=((-10.0, 35.8, 4.6, 44.2), (-18.5, 27.5, -13.2, 29.5)),
        url="https://ign.es/wmts/pnoa-ma?request=GetTile&service=WMTS&VERSION=1.0.0&Layer=OI.OrthoimageCoverage"
        "&Style=default&Format=image/jpeg&TileMatrixSet=GoogleMapsCompatible&TileMatrix={z}&TileRow={y}&TileCol={x}",
        max_zoom=19,
        coverage="Spain (mainland, Balearics, Canaries)",
        revisit="several partial updates a year",
        license="Spanish re-use of public-sector information (view with attribution)",
        attribution="IGN España (PNOA)",
        info_url="https://pnoa.ign.es/pnoa-imagen/visualizadores-y-servicios-web",
    ),
    OrthoLayer(
        key="ortho-ch",
        name="Switzerland SWISSIMAGE 10 cm (swisstopo, view-only)",
        platform="Aerial orthophoto",
        gsd=0.1,
        boxes=((5.8, 45.7, 10.7, 47.95),),
        url="https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage-product/default/current/3857/{z}/{x}/{y}.jpeg",
        max_zoom=20,
        coverage="Switzerland",
        revisit="updated annually",
        license="swisstopo open data (view with attribution)",
        attribution="swisstopo",
        info_url="https://www.swisstopo.admin.ch/en/geodata/images/ortho/swissimage10.html",
    ),
    OrthoLayer(
        key="ortho-at",
        name="Austria basemap.at orthophoto 30 cm (view-only)",
        platform="Aerial orthophoto",
        gsd=0.3,
        boxes=((9.4, 46.3, 17.3, 49.1),),
        url="https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857/{z}/{y}/{x}.jpeg",
        max_zoom=19,
        coverage="Austria",
        revisit="updated yearly",
        license="basemap.at terms (view with attribution)",
        attribution="basemap.at",
        info_url="https://www.basemap.at/",
    ),
    OrthoLayer(
        key="ortho-nl",
        name="Netherlands Actueel ortho HR (Beeldmateriaal Nederland, view-only)",
        platform="Aerial orthophoto",
        gsd=0.08,
        boxes=((3.2, 50.7, 7.3, 53.6),),
        url="https://service.pdok.nl/hwh/luchtfotorgb/wmts/v1_0/Actueel_orthoHR/EPSG:3857/{z}/{x}/{y}.jpeg",
        max_zoom=19,
        coverage="Netherlands",
        revisit="updated regularly",
        license="open data, CC BY 4.0 (view with attribution)",
        attribution="Beeldmateriaal Nederland / Kadaster",
        info_url="https://www.pdok.nl/introductie/-/article/luchtfotorgb",
    ),
    OrthoLayer(
        key="ortho-jp",
        name="Japan GSI seamless aerial photo (view-only)",
        platform="Aerial orthophoto",
        gsd=0.5,
        boxes=((122.9, 20.2, 154.0, 45.6),),
        url="https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
        max_zoom=18,
        coverage="Japan",
        revisit="updated irregularly",
        license="GSI terms of use (view with attribution)",
        attribution="Geospatial Information Authority of Japan",
        info_url="https://maps.gsi.go.jp/development/ichiran.html",
    ),
)


# ---- when was this spot flown? ------------------------------------------------------------------


def _flown_ch(c: httpx.Client, lat: float, lon: float) -> str | None:
    r = c.get(
        "https://api3.geo.admin.ch/rest/services/api/MapServer/identify",
        params={"geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "sr": 4326, "tolerance": 0, "returnGeometry": "false", "f": "json",
                "layers": "all:ch.swisstopo.images-swissimage-dop10.metadata"},
    )  # fmt: skip
    got = [x["attributes"].get("datenstand") for x in r.json().get("results") or []]
    return max((str(x) for x in got if x), default=None)


def _flown_fr(c: httpx.Client, lat: float, lon: float) -> str | None:
    r = c.get(
        "https://data.geopf.fr/wfs/ows",
        params={"SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature", "OUTPUTFORMAT": "application/json", "COUNT": 5, "PROPERTYNAME": "date_vol",
                "TYPENAMES": "ORTHOIMAGERY.ORTHOPHOTOS.GRAPHE-MOSAIQUAGE:graphe_bdortho", "CQL_FILTER": f"INTERSECTS(geom,POINT({lat} {lon}))"},
    )  # fmt: skip
    return max((f["properties"]["date_vol"][:10] for f in r.json().get("features") or [] if f["properties"].get("date_vol")), default=None)


def _flown_es(c: httpx.Client, lat: float, lon: float) -> str | None:
    d = 0.005
    r = c.get(
        "https://www.ign.es/wms-inspire/pnoa-ma",
        params={"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetFeatureInfo", "LAYERS": "OI.MosaicElement", "QUERY_LAYERS": "OI.MosaicElement", "STYLES": "",
                "CRS": "EPSG:4326", "BBOX": f"{lat - d},{lon - d},{lat + d},{lon + d}", "WIDTH": 101, "HEIGHT": 101, "I": 50, "J": 50, "INFO_FORMAT": "text/plain"},
    )  # fmt: skip
    m = re.search(r"FECHA = '(\d{4}(?:-\d\d){0,2})'", r.text)
    return m[1] if m else None


FLOWN: dict[str, Callable[[httpx.Client, float, float], str | None]] = {"ortho-ch": _flown_ch, "ortho-fr": _flown_fr, "ortho-es": _flown_es}


@functools.lru_cache(maxsize=512)
def flown(key: str, lat: float, lon: float) -> str | None:
    """Survey date as the agency gives it ("2024", "2023-07" or a full day), or None."""
    if key not in FLOWN:
        return None
    try:
        with client() as c:
            return FLOWN[key](c, lat, lon)
    except (httpx.HTTPError, ValueError, KeyError):
        return None


@functools.lru_cache(maxsize=512)
def has_picture(url: str, x: int, y: int, z: int) -> bool:
    """Is there a photo in this tile? Outside the country it is missing or one flat colour."""
    with client() as c:
        r = c.get(url.format(x=x, y=y, z=z))
    if r.status_code in (400, 404, 204):
        return False
    r.raise_for_status()
    try:
        return float(np.asarray(Image.open(io.BytesIO(r.content)).convert("L"), float).std()) >= 1.0
    except OSError:
        return False


def _mid(when: str) -> datetime:
    """A date to sort by: the middle of the year or month when that is all we know."""
    p = [int(x) for x in when.split("-")]
    return datetime(p[0], p[1] if len(p) > 1 else 7, p[2] if len(p) > 2 else 15 if len(p) > 1 else 1, tzinfo=timezone.utc)


class Ortho:
    """One national, live, view-only tile layer."""

    def __init__(self, layer: OrthoLayer):
        self.layer = layer
        self.info = SourceInfo(
            key=layer.key,
            name=layer.name,
            sensor="optical",
            resolution=f"{layer.gsd * 100:g} cm aerial orthophoto (view-only)",
            coverage=layer.coverage,
            revisit=layer.revisit,
            license=layer.license,
            best_gsd=layer.gsd,
        )

    def search(self, aoi: AOI, start: datetime, end: datetime, *, max_cloud: float | None = None, limit: int = 50) -> list[Scene]:
        now = datetime.now(timezone.utc)
        lat, lon = aoi.center
        ly = self.layer
        archive = end < now - timedelta(days=1)
        if not ly.covers(lat, lon) or archive and ly.key not in FLOWN:
            return []
        if not has_picture(ly.url, *lonlat_to_tile(lon, lat, 16), 16):
            return []
        when = flown(ly.key, round(lat, 4), round(lon, 4))
        if archive and not (when and start <= _mid(when) <= end):
            return []  # the current mosaic, not an archive: only offered for the past if it was flown then
        return [
            Scene(
                id=f"{ly.key}-current",
                source=ly.key,
                platform=ly.platform,
                sensor="optical",
                datetime=_mid(when) if when else now,
                gsd=ly.gsd,
                bbox=aoi.bbox,
                item_url=ly.info_url,
                license=ly.license,
                attribution=ly.attribution,
                render=Render(kind="xyz", hrefs=[ly.url]),
                extra={"live": True, "view_only": True, "max_zoom": ly.max_zoom, **({"survey": when} if when else {"undated": True})},
            )
        ]


ORTHO: tuple[Ortho, ...] = tuple(Ortho(layer) for layer in LAYERS)
