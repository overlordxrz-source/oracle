"""National orthophoto mosaics: free aerial imagery at 8-50 cm, view-only tile layers.

These are not satellite scenes: they are each country's official aerial survey
mosaic, served as Web Mercator XYZ/WMTS tiles by the national mapping agency.
There is no capture date or cloud score per request, so every layer appears as a
single "current" scene (today's date) whenever the selected point is inside the
country. The web console streams the tiles straight from the provider with
attribution; Oracle does not download or cache them.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from ..geo import AOI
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
        max_zoom=21,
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
        if end < now - timedelta(days=1):
            return []  # a live mosaic, not a dated archive
        lat, lon = aoi.center
        if not self.layer.covers(lat, lon):
            return []
        ly = self.layer
        return [
            Scene(
                id=f"{ly.key}-current",
                source=ly.key,
                platform=ly.platform,
                sensor="optical",
                datetime=now,
                gsd=ly.gsd,
                bbox=aoi.bbox,
                item_url=ly.info_url,
                license=ly.license,
                attribution=ly.attribution,
                render=Render(kind="xyz", hrefs=[ly.url]),
                extra={"live": True, "view_only": True, "max_zoom": ly.max_zoom},
            )
        ]


ORTHO: tuple[Ortho, ...] = tuple(Ortho(layer) for layer in LAYERS)
