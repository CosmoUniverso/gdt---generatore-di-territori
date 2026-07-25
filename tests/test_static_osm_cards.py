from __future__ import annotations

from pathlib import Path

from PIL import Image

from territori.export.static_osm_cards import (
    _choose_zoom,
    export_static_osm_card_bundle,
    read_map_payload,
)


def _payload() -> dict:
    return {
        "points": [
            {
                "territory": 1,
                "lat": 45.0,
                "lon": 9.0,
                "street": "Via Alfa",
                "address": "Via Alfa 10",
                "families": 10,
                "row": 1,
            },
            {
                "territory": 1,
                "lat": 45.0004,
                "lon": 9.0003,
                "street": "Via Alfa",
                "address": "Via Alfa 12",
                "families": 12,
                "row": 2,
            },
            {
                "territory": 2,
                "lat": 45.0010,
                "lon": 9.0010,
                "street": "Via Beta",
                "address": "Via Beta 1",
                "families": 7,
                "row": 3,
            },
        ],
        "areas": [],
        "specialGroups": [],
    }


def test_read_map_payload_extracts_points(tmp_path: Path) -> None:
    html = tmp_path / "map.html"
    html.write_text(
        'prefix const payload={"points":[{"territory":1,"lat":45.0,"lon":9.0}],"areas":[]}; const map={} suffix',
        encoding="utf-8",
    )
    payload = read_map_payload(html)
    assert len(payload["points"]) == 1
    assert payload["points"][0]["territory"] == 1


def test_single_point_keeps_neighbourhood_context() -> None:
    point = [{"lat": 45.0, "lon": 9.0}]
    assert _choose_zoom(point) == 17


def test_export_writes_clean_fronts_and_address_backs(tmp_path: Path, monkeypatch) -> None:
    def fake_fetch_tile(tile_cache_dir: Path, z: int, x: int, y: int, *, user_agent: str = ""):
        return Image.new("RGB", (256, 256), (240, 240, 240))

    monkeypatch.setattr("territori.export.static_osm_cards._fetch_tile", fake_fetch_tile)
    destination = tmp_path / "cards"
    manifest = export_static_osm_card_bundle(_payload(), destination, tile_cache_dir=tmp_path / "cache")

    assert manifest["schema_version"] == 2
    assert manifest["style"] == "clean_static_osm_cards"
    assert manifest["count"] == 2
    assert manifest["errors"] == []
    assert (destination / "territorio_001_front.png").is_file()
    assert (destination / "territorio_001_back.png").is_file()
    assert (destination / "territorio_002_front.png").is_file()
    assert (destination / "territorio_002_back.png").is_file()
    assert (destination / "manifest.json").is_file()

    front = Image.open(destination / "territorio_001_front.png").convert("RGB")
    assert front.size == (1024, 720)
    # RC10 used a red header/border. The clean renderer must not paint it.
    red_like_pixels = 0
    for x in range(0, front.width, 32):
        r, g, b = front.getpixel((x, 4))
        if r > 160 and g < 80 and b < 80:
            red_like_pixels += 1
    assert red_like_pixels == 0

    item = manifest["items"][0]
    assert item["front_png"].endswith("_front.png")
    assert item["back_png"].endswith("_back.png")
    assert item["zoom"] >= 13


def test_export_writes_front_and_back_jpgs(tmp_path: Path, monkeypatch) -> None:
    def fake_fetch_tile(tile_cache_dir: Path, z: int, x: int, y: int, *, user_agent: str = ""):
        return Image.new("RGB", (256, 256), (230, 230, 250))

    monkeypatch.setattr("territori.export.static_osm_cards._fetch_tile", fake_fetch_tile)
    manifest = export_static_osm_card_bundle(
        _payload(),
        tmp_path / "cards",
        tile_cache_dir=tmp_path / "cache",
        render_jpg=True,
    )
    assert manifest["count"] == 2
    assert (tmp_path / "cards" / "territorio_001_front.jpg").is_file()
    assert (tmp_path / "cards" / "territorio_001_back.jpg").is_file()
    assert manifest["items"][0]["front_jpg"].endswith(".jpg")
    assert manifest["items"][0]["back_jpg"].endswith(".jpg")


def test_export_removes_stale_cards(tmp_path: Path, monkeypatch) -> None:
    def fake_fetch_tile(tile_cache_dir: Path, z: int, x: int, y: int, *, user_agent: str = ""):
        return Image.new("RGB", (256, 256), (240, 240, 240))

    monkeypatch.setattr("territori.export.static_osm_cards._fetch_tile", fake_fetch_tile)
    destination = tmp_path / "cards"
    destination.mkdir()
    stale = destination / "territorio_999_front.png"
    stale.write_bytes(b"old")
    export_static_osm_card_bundle(_payload(), destination, tile_cache_dir=tmp_path / "cache")
    assert not stale.exists()
