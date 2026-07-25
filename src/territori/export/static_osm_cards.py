from __future__ import annotations

import io
import json
import math
import os
import re
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont

from territori.utils import canonical_json_bytes, sha256_file

TILE_SIZE = 256
CARD_WIDTH = 1024
CARD_HEIGHT = 720
MIN_ZOOM = 13
MAX_ZOOM = 19
SINGLE_POINT_ZOOM = 17
FIT_WIDTH_RATIO = 0.88
FIT_HEIGHT_RATIO = 0.84
DEFAULT_USER_AGENT = "GeneratoreDiTerritori/16.0.0rc11 clean-static-osm-cards"
MARKER_FILL = (21, 101, 192)
MARKER_OUTLINE = (255, 255, 255)
TEXT_DARK = (28, 35, 48)
TEXT_MUTED = (88, 99, 116)
PANEL_FILL = (255, 255, 255)
PANEL_OUTLINE = (214, 220, 229)


class TileFetchError(RuntimeError):
    """Raised when OpenStreetMap raster tiles cannot be downloaded."""


def read_map_payload(html_path: Path) -> dict[str, Any]:
    text = html_path.read_text(encoding="utf-8")
    match = re.search(r"const payload=(\{.*?\});\s*const map=", text, re.S)
    if not match:
        raise ValueError(f"Payload mappa non trovato in {html_path}")
    return json.loads(match.group(1))


def _focus_points(payload: dict[str, Any], territory: int) -> list[dict[str, Any]]:
    points = [item for item in payload.get("points", []) if int(item["territory"]) == territory]
    if not points:
        raise ValueError(f"Territorio {territory} non presente nella mappa")
    return sorted(
        points,
        key=lambda item: (
            str(item.get("street", "")).casefold(),
            str(item.get("address", "")).casefold(),
            int(item.get("row", -1)),
        ),
    )


def _latlon_to_world(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    lat = max(min(lat, 85.05112878), -85.05112878)
    siny = math.sin(math.radians(lat))
    scale = TILE_SIZE * (2**zoom)
    x = (lon + 180.0) / 360.0 * scale
    y = (0.5 - math.log((1 + siny) / (1 - siny)) / (4 * math.pi)) * scale
    return x, y


def _choose_zoom(points: list[dict[str, Any]]) -> int:
    """Fit all addresses tightly while retaining useful nearby-road context.

    Single-address territories are deliberately capped at z17. At z18-z19 the
    image often contains only a building footprint and no readable road name.
    Multi-address territories use more of the canvas than RC10, which removes
    the excessive empty context visible in elongated or compact territories.
    """

    if len(points) == 1:
        return SINGLE_POINT_ZOOM

    lats = [float(p["lat"]) for p in points]
    lons = [float(p["lon"]) for p in points]
    min_lat, max_lat = min(lats), max(lats)
    min_lon, max_lon = min(lons), max(lons)
    upper_zoom = 18 if len(points) == 2 else MAX_ZOOM
    for zoom in range(upper_zoom, MIN_ZOOM - 1, -1):
        x1, y1 = _latlon_to_world(min_lat, min_lon, zoom)
        x2, y2 = _latlon_to_world(max_lat, max_lon, zoom)
        span_x = abs(x2 - x1)
        span_y = abs(y2 - y1)
        if span_x <= CARD_WIDTH * FIT_WIDTH_RATIO and span_y <= CARD_HEIGHT * FIT_HEIGHT_RATIO:
            return zoom
    return MIN_ZOOM


def _viewport(points: list[dict[str, Any]], zoom: int) -> tuple[float, float, float, float]:
    world = [_latlon_to_world(float(point["lat"]), float(point["lon"]), zoom) for point in points]
    min_x = min(x for x, _ in world)
    max_x = max(x for x, _ in world)
    min_y = min(y for _, y in world)
    max_y = max(y for _, y in world)
    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2
    left = center_x - CARD_WIDTH / 2
    top = center_y - CARD_HEIGHT / 2
    return left, top, left + CARD_WIDTH, top + CARD_HEIGHT


def _tile_cache_path(tile_cache_dir: Path, z: int, x: int, y: int) -> Path:
    return tile_cache_dir / str(z) / str(x) / f"{y}.png"


def _fetch_tile(
    tile_cache_dir: Path,
    z: int,
    x: int,
    y: int,
    *,
    user_agent: str = DEFAULT_USER_AGENT,
) -> Image.Image:
    max_index = 2**z
    if x < 0 or y < 0 or x >= max_index or y >= max_index:
        return Image.new("RGB", (TILE_SIZE, TILE_SIZE), (242, 242, 242))
    tile_path = _tile_cache_path(tile_cache_dir, z, x, y)
    if tile_path.exists():
        return Image.open(tile_path).convert("RGB")
    tile_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://tile.openstreetmap.org/{z}/{x}/{y}.png"
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = response.read()
    except Exception as exc:  # pragma: no cover - network dependent
        raise TileFetchError(f"Impossibile scaricare tile OSM {z}/{x}/{y}: {exc}") from exc
    tile_path.write_bytes(data)
    return Image.open(io.BytesIO(data)).convert("RGB")


def _font_candidates(*, bold: bool) -> list[Path]:
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates: list[Path] = []
    if bold:
        candidates.extend(
            [
                windows / "segoeuib.ttf",
                windows / "arialbd.ttf",
                Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
                Path("/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
                Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
            ]
        )
    candidates.extend(
        [
            windows / "segoeui.ttf",
            windows / "arial.ttf",
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
            Path("/System/Library/Fonts/SFNS.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        ]
    )
    return candidates


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _font_candidates(bold=bold):
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def _text_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    *,
    font: ImageFont.ImageFont,
    anchor: str = "la",
    padding_x: int = 8,
    padding_y: int = 5,
) -> tuple[int, int, int, int]:
    raw = draw.textbbox(xy, text, font=font, anchor=anchor, stroke_width=0)
    return (
        int(raw[0] - padding_x),
        int(raw[1] - padding_y),
        int(raw[2] + padding_x),
        int(raw[3] + padding_y),
    )


def _intersects(box: tuple[int, int, int, int], occupied: Iterable[tuple[int, int, int, int]]) -> bool:
    left, top, right, bottom = box
    if left < 4 or top < 4 or right > CARD_WIDTH - 4 or bottom > CARD_HEIGHT - 4:
        return True
    for other in occupied:
        if not (right < other[0] or left > other[2] or bottom < other[1] or top > other[3]):
            return True
    return False


def _draw_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    radius: int = 10,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=PANEL_FILL, outline=PANEL_OUTLINE, width=1)


def _street_positions(points: list[dict[str, Any]], zoom: int, left: float, top: float) -> dict[str, tuple[float, float]]:
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for point in points:
        street = str(point.get("street") or "").strip()
        if not street:
            continue
        x, y = _latlon_to_world(float(point["lat"]), float(point["lon"]), zoom)
        grouped[street].append((x - left, y - top))
    output: dict[str, tuple[float, float]] = {}
    for street, positions in grouped.items():
        ordered_x = sorted(position[0] for position in positions)
        ordered_y = sorted(position[1] for position in positions)
        middle = len(positions) // 2
        if len(positions) % 2:
            output[street] = (ordered_x[middle], ordered_y[middle])
        else:
            output[street] = (
                (ordered_x[middle - 1] + ordered_x[middle]) / 2,
                (ordered_y[middle - 1] + ordered_y[middle]) / 2,
            )
    return output


def _draw_clean_overlay(
    canvas: Image.Image,
    points: list[dict[str, Any]],
    territory: int,
    zoom: int,
    left: float,
    top: float,
) -> None:
    draw = ImageDraw.Draw(canvas)
    occupied: list[tuple[int, int, int, int]] = []

    title_font = _load_font(22, bold=True)
    meta_font = _load_font(14)
    title = f"Territorio {territory}"
    families = sum(int(point.get("families", 0)) for point in points)
    meta = f"{len(points)} indirizzi · {families} famiglie"
    title_box = (14, 14, 254, 74)
    _draw_panel(draw, title_box, radius=12)
    draw.text((28, 26), title, font=title_font, fill=TEXT_DARK, anchor="la")
    draw.text((28, 55), meta, font=meta_font, fill=TEXT_MUTED, anchor="la")
    occupied.append(title_box)

    street_names = []
    seen_streets: set[str] = set()
    for point in points:
        street = str(point.get("street") or "").strip()
        if street and street not in seen_streets:
            seen_streets.add(street)
            street_names.append(street)
    streets_text = "Vie: " + " · ".join(street_names)
    streets_font = _load_font(15, bold=True)
    max_street_width = CARD_WIDTH - 300
    words = streets_text.split(" ")
    street_lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        if draw.textlength(trial, font=streets_font) <= max_street_width:
            current = trial
        else:
            if current:
                street_lines.append(current)
            current = word
    if current:
        street_lines.append(current)
    street_lines = street_lines[:3]
    street_panel_height = 18 + 20 * len(street_lines)
    streets_box = (270, 14, CARD_WIDTH - 14, 14 + street_panel_height)
    _draw_panel(draw, streets_box, radius=12)
    for line_index, line in enumerate(street_lines):
        draw.text(
            (286, 26 + line_index * 20),
            line,
            font=streets_font,
            fill=TEXT_DARK,
            anchor="la",
        )
    occupied.append(streets_box)

    street_font = _load_font(18, bold=True)
    for street, (x, y) in sorted(_street_positions(points, zoom, left, top).items()):
        candidate_offsets = ((0, -34), (0, 34), (42, 0), (-42, 0), (0, 0))
        for dx, dy in candidate_offsets:
            position = (x + dx, y + dy)
            box = _text_box(draw, position, street, font=street_font, anchor="mm", padding_x=6, padding_y=3)
            if _intersects(box, occupied):
                continue
            draw.text(
                position,
                street,
                font=street_font,
                fill=TEXT_DARK,
                anchor="mm",
                stroke_width=4,
                stroke_fill=(255, 255, 255),
            )
            occupied.append(box)
            break

    marker_font = _load_font(13, bold=True)
    civic_font = _load_font(16, bold=True)
    point_positions: list[tuple[int, dict[str, Any], float, float]] = []
    for sequence, point in enumerate(points, 1):
        wx, wy = _latlon_to_world(float(point["lat"]), float(point["lon"]), zoom)
        point_positions.append((sequence, point, wx - left, wy - top))

    for sequence, point, px, py in point_positions:
        radius = 12
        draw.ellipse(
            [px - radius, py - radius, px + radius, py + radius],
            fill=MARKER_FILL,
            outline=MARKER_OUTLINE,
            width=3,
        )
        draw.text((px, py + 0.5), str(sequence), font=marker_font, fill="white", anchor="mm")

        address = str(point.get("address") or "").strip()
        street = str(point.get("street") or "").strip()
        civic = address
        if street and address.casefold().startswith(street.casefold()):
            civic = address[len(street) :].strip(" ,-") or address
        candidate_offsets = ((18, -22), (18, 22), (-18, -22), (-18, 22), (0, 29), (0, -29))
        for dx, dy in candidate_offsets:
            anchor = "la" if dx > 0 else "ra" if dx < 0 else "ma"
            position = (px + dx, py + dy)
            box = _text_box(draw, position, civic, font=civic_font, anchor=anchor, padding_x=7, padding_y=4)
            if _intersects(box, occupied):
                continue
            _draw_panel(draw, box, radius=7)
            draw.text(position, civic, font=civic_font, fill=TEXT_DARK, anchor=anchor)
            occupied.append(box)
            break

    attribution_font = _load_font(11)
    attribution = "© OpenStreetMap contributors"
    box = _text_box(
        draw,
        (CARD_WIDTH - 12, CARD_HEIGHT - 10),
        attribution,
        font=attribution_font,
        anchor="rs",
        padding_x=5,
        padding_y=3,
    )
    _draw_panel(draw, box, radius=5)
    draw.text(
        (CARD_WIDTH - 12, CARD_HEIGHT - 10),
        attribution,
        font=attribution_font,
        fill=TEXT_MUTED,
        anchor="rs",
    )


def _render_card(
    points: list[dict[str, Any]],
    territory: int,
    *,
    tile_cache_dir: Path,
) -> tuple[Image.Image, int]:
    zoom = _choose_zoom(points)
    left, top, right, bottom = _viewport(points, zoom)
    tx0, ty0 = int(math.floor(left / TILE_SIZE)), int(math.floor(top / TILE_SIZE))
    tx1, ty1 = int(math.floor((right - 1) / TILE_SIZE)), int(math.floor((bottom - 1) / TILE_SIZE))

    # Tiles are composited on a map-only surface. This prevents negative tile
    # offsets from ever covering a header/legend, which was the RC10 bug.
    canvas = Image.new("RGB", (CARD_WIDTH, CARD_HEIGHT), (246, 247, 249))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            tile = _fetch_tile(tile_cache_dir, zoom, tx, ty)
            px = int(round(tx * TILE_SIZE - left))
            py = int(round(ty * TILE_SIZE - top))
            canvas.paste(tile, (px, py))

    _draw_clean_overlay(canvas, points, territory, zoom, left, top)
    return canvas, zoom


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    ellipsis = "…"
    candidate = text
    while candidate and draw.textlength(candidate + ellipsis, font=font) > max_width:
        candidate = candidate[:-1]
    return (candidate.rstrip() + ellipsis) if candidate else ellipsis


def _render_back_card(points: list[dict[str, Any]], territory: int) -> Image.Image:
    canvas = Image.new("RGB", (CARD_WIDTH, CARD_HEIGHT), (250, 251, 253))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(30, bold=True)
    meta_font = _load_font(16)
    heading_font = _load_font(15, bold=True)
    row_font = _load_font(16)
    row_bold = _load_font(16, bold=True)

    draw.text((36, 34), f"Territorio {territory} · elenco indirizzi", font=title_font, fill=TEXT_DARK, anchor="la")
    families = sum(int(point.get("families", 0)) for point in points)
    draw.text(
        (36, 72),
        f"{len(points)} indirizzi · {families} famiglie · i numeri corrispondono ai marker della piantina",
        font=meta_font,
        fill=TEXT_MUTED,
        anchor="la",
    )
    draw.line((36, 100, CARD_WIDTH - 36, 100), fill=(186, 198, 214), width=2)

    rows_per_column = 16
    column_gap = 28
    column_width = (CARD_WIDTH - 72 - column_gap) // 2
    row_height = 35
    start_y = 130
    max_rows = rows_per_column * 2
    if len(points) > max_rows:
        raise ValueError(
            f"Territorio {territory}: {len(points)} indirizzi non entrano nel retro singolo ({max_rows})"
        )

    for column in range(2):
        left = 36 + column * (column_width + column_gap)
        draw.text((left, 116), "N°", font=heading_font, fill=TEXT_MUTED, anchor="la")
        draw.text((left + 42, 116), "Indirizzo", font=heading_font, fill=TEXT_MUTED, anchor="la")
        draw.text((left + column_width, 116), "Fam.", font=heading_font, fill=TEXT_MUTED, anchor="ra")

    for index, point in enumerate(points, 1):
        column = (index - 1) // rows_per_column
        row = (index - 1) % rows_per_column
        left = 36 + column * (column_width + column_gap)
        y = start_y + row * row_height
        if row % 2 == 0:
            draw.rounded_rectangle(
                (left - 6, y - 5, left + column_width + 6, y + row_height - 7),
                radius=6,
                fill=(244, 247, 251),
            )
        draw.ellipse((left, y, left + 24, y + 24), fill=MARKER_FILL)
        draw.text((left + 12, y + 12), str(index), font=_load_font(11, bold=True), fill="white", anchor="mm")
        address = str(point.get("address") or "").strip()
        address = _fit_text(draw, address, row_font, column_width - 112)
        draw.text((left + 42, y + 12), address, font=row_font, fill=TEXT_DARK, anchor="lm")
        draw.text(
            (left + column_width, y + 12),
            str(int(point.get("families", 0))),
            font=row_bold,
            fill=TEXT_DARK,
            anchor="rm",
        )

    draw.text(
        (CARD_WIDTH - 36, CARD_HEIGHT - 26),
        "Generatore di Territori · scheda retro",
        font=_load_font(12),
        fill=TEXT_MUTED,
        anchor="ra",
    )
    return canvas


def _remove_stale_cards(destination: Path) -> None:
    for pattern in ("territorio_*_front.png", "territorio_*_front.jpg", "territorio_*_back.png", "territorio_*_back.jpg"):
        for path in destination.glob(pattern):
            path.unlink()


def export_static_osm_card_bundle(
    map_payload: dict[str, Any],
    destination: Path,
    *,
    tile_cache_dir: Path,
    render_jpg: bool = False,
    render_backs: bool = True,
) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=True)
    tile_cache_dir.mkdir(parents=True, exist_ok=True)
    _remove_stale_cards(destination)
    territories = sorted({int(item["territory"]) for item in map_payload.get("points", [])})
    diagnostics: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    fatal_fetch_error: str | None = None
    for territory in territories:
        points = _focus_points(map_payload, territory)
        png_path = destination / f"territorio_{territory:03d}_front.png"
        if fatal_fetch_error is not None:
            diagnostics.append(
                {"territory": territory, "error": f"Saltato dopo errore iniziale tile OSM: {fatal_fetch_error}"}
            )
            continue
        try:
            image, zoom = _render_card(points, territory, tile_cache_dir=tile_cache_dir)
            image.save(png_path, format="PNG")
            item: dict[str, Any] = {
                "territory": territory,
                "families": sum(int(point.get("families", 0)) for point in points),
                "units": len(points),
                "zoom": zoom,
                "front_png": png_path.name,
                "front_png_sha256": sha256_file(png_path),
            }
            if render_backs:
                back_path = destination / f"territorio_{territory:03d}_back.png"
                back = _render_back_card(points, territory)
                back.save(back_path, format="PNG")
                item["back_png"] = back_path.name
                item["back_png_sha256"] = sha256_file(back_path)
            if render_jpg:
                jpg_path = destination / f"territorio_{territory:03d}_front.jpg"
                image.convert("RGB").save(jpg_path, format="JPEG", quality=92, optimize=True)
                item["front_jpg"] = jpg_path.name
                item["front_jpg_sha256"] = sha256_file(jpg_path)
                if render_backs:
                    back_jpg_path = destination / f"territorio_{territory:03d}_back.jpg"
                    back.convert("RGB").save(back_jpg_path, format="JPEG", quality=92, optimize=True)
                    item["back_jpg"] = back_jpg_path.name
                    item["back_jpg_sha256"] = sha256_file(back_jpg_path)
            items.append(item)
        except TileFetchError as exc:  # pragma: no cover - network/runtime dependent
            fatal_fetch_error = str(exc)
            diagnostics.append({"territory": territory, "error": fatal_fetch_error})
        except Exception as exc:  # pragma: no cover - runtime dependent
            diagnostics.append({"territory": territory, "error": str(exc)})
    manifest = {
        "schema_version": 2,
        "style": "clean_static_osm_cards",
        "front_design": "tight_fit_neutral_no_red_border",
        "backs_enabled": render_backs,
        "count": len(items),
        "errors": diagnostics,
        "items": items,
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    return manifest
