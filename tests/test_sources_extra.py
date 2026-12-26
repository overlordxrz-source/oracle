"""Offline tests for the free high-resolution additions: national orthos and Copernicus EMS."""

from datetime import datetime, timezone

import pytest

from oracle.geo import AOI
from oracle.guard import check_href
from oracle.search import rank
from oracle.sources import SOURCES, get
from oracle.sources.cems import CEMS, _centroid, _cog_for, _polygon
from oracle.sources.ortho import LAYERS, ORTHO

NOW = datetime.now(timezone.utc)
PAST = datetime(2024, 1, 1, tzinfo=timezone.utc)
COG_DIR = "EMSR940/AOI01/GRA_PRODUCT/EMSR940_AOI01_GRA_PRODUCT_"
COG_WV = COG_DIR + "WORLDVIEW3_20261214_0533_ORTHO_cog.tif"
COG_S2 = COG_DIR + "SENTINEL2_20261214_0533_ORTHO_cog.tif"


def test_ortho_layers_are_registered_and_cover_their_countries():
    for layer in LAYERS:
        assert layer.key in SOURCES
        assert "{z}" in layer.url and "{x}" in layer.url and "{y}" in layer.url
        assert layer.attribution and layer.license
    fr = get("ortho-fr")
    assert isinstance(fr, type(ORTHO[0]))
    assert fr.search(AOI.from_point(48.8566, 2.3522), PAST, NOW)
    assert not fr.search(AOI.from_point(42.00991, 23.09477), PAST, NOW)  # Bulgaria: not covered
    assert not fr.search(AOI.from_point(48.8566, 2.3522), PAST, datetime(2024, 2, 1, tzinfo=timezone.utc))  # live, not archive


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import oracle.sources.cems as cems_mod
    import oracle.sources.ortho as ortho_mod

    monkeypatch.setattr(ortho_mod, "has_picture", lambda url, x, y, z: True)
    monkeypatch.setattr(ortho_mod, "flown", lambda key, lat, lon: {"ortho-fr": "2024-08-22", "ortho-ch": "2024"}.get(key))
    monkeypatch.setattr(cems_mod, "_pixel_m", lambda href: 0.5)


def test_ortho_says_when_it_was_flown_and_where_it_is_blank(monkeypatch):
    import oracle.sources.ortho as ortho_mod

    paris = AOI.from_point(48.8566, 2.3522)
    fr = get("ortho-fr")
    (s,) = fr.search(paris, PAST, NOW)
    assert s.date == "2024-08-22"
    # an old window gets it only if it was flown then
    utc = timezone.utc
    assert fr.search(paris, datetime(2024, 8, 1, tzinfo=utc), datetime(2024, 9, 1, tzinfo=utc))
    assert not fr.search(paris, datetime(2023, 8, 1, tzinfo=utc), datetime(2023, 9, 1, tzinfo=utc))
    (v,) = get("ortho-at").search(AOI.from_point(48.2, 16.37), PAST, NOW)
    assert v.date == "undated"
    # Brussels lies in the French box but has no French photo
    monkeypatch.setattr(ortho_mod, "has_picture", lambda url, x, y, z: False)
    assert not fr.search(AOI.from_point(50.85, 4.35), PAST, NOW)


def test_ortho_scene_is_xyz_and_view_only():
    s = get("ortho-ch").search(AOI.from_point(46.948, 7.4474), PAST, NOW)[0]
    assert s.render.kind == "xyz" and s.extra["view_only"] is True
    assert s.render.hrefs[0].startswith("https://wmts.geo.admin.ch/")
    assert s.extra["max_zoom"] == 20 and s.gsd == 0.1
    assert s.source == "ortho-ch"


def test_cems_parsing_helpers():
    assert _centroid("POINT (73.22560241262677 2.283552587445973)") == pytest.approx((73.2256024, 2.2835526))
    poly = _polygon("POLYGON ((73.5 2.0, 73.6 2.0, 73.6 2.1, 73.5 2.1, 73.5 2.0))")
    assert poly is not None
    bbox, geom = poly
    assert bbox == pytest.approx((73.5, 2.0, 73.6, 2.1))
    assert geom["type"] == "Polygon" and len(geom["coordinates"][0]) == 5
    assert _polygon("MULTIPOLYGON (((10 20, 11 20, 11 21, 10 20)))") is not None
    assert _polygon(None) is None and _polygon("POLYGON EMPTY") is None

    product = {
        "layers": [
            {"name": COG_WV, "format": "cog"},
            {"name": "EMSR940/AOI01/product.vt", "format": "vt"},
        ]
    }
    image = {"fileName": "EMSR940_AOI01_GRA_PRODUCT_WORLDVIEW3_20261214_0533_ORTHO.tif"}
    assert _cog_for(product, image).endswith("_cog.tif")
    assert _cog_for(product, {"fileName": "other.tif"}) is None


FAKE_ACT = {
    "code": "EMSR940",
    "name": "Flood in Maldives",
    "activationTime": "2026-12-12T12:58:00",
    "aws_bucket": "https://rapidmapping-viewer.s3.eu-west-1.amazonaws.com",
    "centroid": "POINT (73.225602 2.283552)",
    "aois": [
        {
            "number": 1,
            "name": "Maabaidhoo",
            "extent": "POLYGON ((73.544941 2.029902, 73.58373 2.142923, 73.546657 2.052767, 73.544941 2.029902))",
            "products": [
                {
                    "type": "GRA",
                    "extent": "POLYGON ((73.544941 2.029902, 73.58373 2.142923, 73.546657 2.052767, 73.544941 2.029902))",
                    "images": [
                        {
                            "sensorName": "WorldView-3",
                            "sensorType": "optical",
                            "resolutionClass": "VHR1",
                            "acquisitionTime": "2026-12-14T05:33:00",
                            "fileName": "EMSR940_AOI01_GRA_PRODUCT_WORLDVIEW3_20261214_0533_ORTHO.tif",
                        },
                        {
                            "sensorName": "Sentinel-2",
                            "sensorType": "optical",
                            "resolutionClass": "HR+",
                            "acquisitionTime": "2026-12-14T05:33:00",
                            "fileName": "EMSR940_AOI01_GRA_PRODUCT_SENTINEL2_20261214_0533_ORTHO.tif",
                        },
                    ],
                    "layers": [
                        {"name": COG_WV, "format": "cog"},
                        {"name": COG_S2, "format": "cog"},
                    ],
                }
            ],
        }
    ],
}


def test_cems_search_builds_scenes_from_activation(monkeypatch, tmp_path):
    import oracle.sources.cems as cems_mod

    monkeypatch.setattr(cems_mod, "CACHE", tmp_path)
    brief = {"code": "EMSR940", "activationTime": FAKE_ACT["activationTime"], "centroid": FAKE_ACT["centroid"]}
    monkeypatch.setattr(cems_mod, "_activations", lambda c: [brief])
    monkeypatch.setattr(cems_mod, "_detail", lambda c, code: FAKE_ACT)
    aoi = AOI.from_point(2.07, 73.55, 5.0)
    dec = datetime(2026, 12, 1, tzinfo=timezone.utc)
    got = CEMS().search(aoi, dec, datetime(2026, 12, 31, tzinfo=timezone.utc))
    assert len(got) == 1  # Sentinel-2 image/layer is skipped
    s = got[0]
    assert s.source == "cems" and s.platform == "WorldView-3"
    assert s.gsd == 0.5 and s.extra["sensor_gsd"] == 0.4  # what the file holds, not the sensor's best
    assert s.render.kind == "rgb8" and s.render.hrefs[0].startswith("https://rapidmapping-viewer.s3.eu-west-1.amazonaws.com/EMSR940/")
    assert s.geometry["type"] == "Polygon" and s.bbox == pytest.approx((73.544941, 2.029902, 73.58373, 2.142923))
    assert "EMSR940" in s.extra["event"]
    check_href(s.render.hrefs[0])  # allowed by the tile-proxy allowlist
    # rank puts sub-metre optical near the top
    assert rank([s])[0] is s
    # outside the window: nothing
    assert CEMS().search(aoi, datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 1, 31, tzinfo=timezone.utc)) == []
    # far from the activation centroid: prefiltered without any detail call
    monkeypatch.setattr(cems_mod, "_detail", lambda c, code: (_ for _ in ()).throw(AssertionError("should not fetch")))
    assert CEMS().search(AOI.from_point(48.8566, 2.3522), dec, datetime(2026, 12, 31, tzinfo=timezone.utc)) == []
