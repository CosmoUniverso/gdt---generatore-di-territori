from __future__ import annotations

import io
import json
import math
import os
import re
import urllib.request
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont

from territori.utils import canonical_json_bytes, sha256_file

TILE_SIZE = 256
CARD_WIDTH = 1024
CARD_HEIGHT = 720
MIN_ZOOM = 13
MAX_ZOOM = 19
SINGLE_POINT_ZOOM = 18
FIT_WIDTH_RATIO = 0.94
FIT_HEIGHT_RATIO = 0.90
DEFAULT_USER_AGENT = "GeneratoreDiTerritori/16.0.0rc12 table-front-map-back"

BLUE_HEADER = (73, 104, 171)
TEXT_DARK = (35, 35, 35)
TEXT_MUTED = (88, 99, 116)
BORDER = (175, 175, 175)
WHITE = (255, 255, 255)
MAP_MARKER_FILL = (225, 74, 62)
MAP_MARKER_OUTLINE = (255, 255, 255)
RED_BAR = (200, 36, 36)


class TileFetchError(RuntimeError):
    pass


def _json_js_constant(text: str, constant: str) -> Any | None:
    # JSONDecoder.raw_decode si arresta correttamente al termine dell'array/oggetto,
    # senza dipendere da `];` / `};` eventualmente presenti nelle stringhe.
    match = re.search(r"\bconst\s+" + re.escape(constant) + r"\s*=\s*", text)
    if not match:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text, match.end())
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON mappa non valido nella costante {constant}: {exc}") from exc
    return value


def _street_of_address(address: str) -> str:
    # Togli il suffisso scale, poi solo il civico finale (non numeri nel nome
    # della strada: per esempio, 'Piazza 24 Maggio 7').
    base = re.split(r"\s+[—–]\s+", address, maxsplit=1)[0].strip()
    match = re.match(r"^(.*?)\s+\d+[a-zA-Z]?(?:[/.-]\w+)*$", base)
    return match.group(1) if match else base


def read_map_payload(html_path: Path) -> dict[str, Any]:
    text = html_path.read_text(encoding="utf-8")
    # RC11/RC12 produceva `const payload={points:[...]}`.
    payload = _json_js_constant(text, "payload")
    if isinstance(payload, dict) and isinstance(payload.get("points"), list):
        return payload

    # Il motore V13, usato dalla RC15 Post1, produce invece
    # `const data=[{territory: ..., points: [...]}, ...]`.
    records = _json_js_constant(text, "data")
    if not isinstance(records, list) or not records:
        raise ValueError(
            f"Payload mappa non trovato in {html_path}: "
            "attesi 'const payload' oppure 'const data'"
        )
    points: list[dict[str, Any]] = []
    territories: set[int] = set()
    for entry in records:
        if not isinstance(entry, dict) or not isinstance(entry.get("points"), list):
            raise ValueError("Formato data V13 non valido: territorio senza points")
        number = int(entry["territory"])
        if number in territories:
            raise ValueError(f"Territorio {number} ripetuto nella mappa")
        territories.add(number)
        for original in entry["points"]:
            if not isinstance(original, dict):
                raise ValueError(f"Punto non valido nel territorio {number}")
            point = dict(original)
            point["territory"] = number
            point.setdefault("street", _street_of_address(str(point.get("address", ""))))
            for field in ("lat", "lon", "families", "address"):
                if field not in point or point[field] is None:
                    raise ValueError(f"Territorio {number}: punto senza {field}")
            points.append(point)
    if not points:
        raise ValueError("Nessun civico nel payload V13")
    return {"points": points, "areas": [], "specialGroups": [], "source": "V13_data"}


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
    if len(points) == 1:
        return SINGLE_POINT_ZOOM
    lats = [float(p["lat"]) for p in points]
    lons = [float(p["lon"]) for p in points]
    min_lat, max_lat = min(lats), max(lats)
    min_lon, max_lon = min(lons), max(lons)
    upper_zoom = 18 if len(points) <= 2 else MAX_ZOOM
    for zoom in range(upper_zoom, MIN_ZOOM - 1, -1):
        x1, y1 = _latlon_to_world(min_lat, min_lon, zoom)
        x2, y2 = _latlon_to_world(max_lat, max_lon, zoom)
        span_x = abs(x2 - x1)
        span_y = abs(y2 - y1)
        if span_x <= CARD_WIDTH * FIT_WIDTH_RATIO and span_y <= (CARD_HEIGHT - 64) * FIT_HEIGHT_RATIO:
            return zoom
    return MIN_ZOOM


def _viewport(points: list[dict[str, Any]], zoom: int) -> tuple[float, float, float, float]:
    world = [_latlon_to_world(float(point["lat"]), float(point["lon"]), zoom) for point in points]
    min_x = min(x for x, _ in world)
    max_x = max(x for x, _ in world)
    min_y = min(y for _, y in world)
    max_y = max(y for _, y in world)
    span_x = max_x - min_x
    span_y = max_y - min_y
    min_pad_x = 80 if len(points) > 1 else 110
    min_pad_y = 80 if len(points) > 1 else 110
    # Use tighter bounds than RC11 while keeping nearby streets readable.
    half_width = max(CARD_WIDTH / 2, span_x / 2 + min_pad_x)
    half_height = max((CARD_HEIGHT - 64) / 2, span_y / 2 + min_pad_y)
    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2
    left = center_x - half_width
    top = center_y - half_height
    right = center_x + half_width
    bottom = center_y + half_height
    return left, top, right, bottom


def _tile_cache_path(tile_cache_dir: Path, z: int, x: int, y: int) -> Path:
    return tile_cache_dir / str(z) / str(x) / f"{y}.png"


def _fetch_tile(tile_cache_dir: Path, z: int, x: int, y: int, *, user_agent: str = DEFAULT_USER_AGENT) -> Image.Image:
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
    except Exception as exc:  # pragma: no cover
        raise TileFetchError(f"Impossibile scaricare tile OSM {z}/{x}/{y}: {exc}") from exc
    tile_path.write_bytes(data)
    return Image.open(io.BytesIO(data)).convert("RGB")


def _font_candidates(*, bold: bool) -> list[Path]:
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates: list[Path] = []
    if bold:
        candidates.extend([
            windows / "arialbd.ttf",
            windows / "segoeuib.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
        ])
    candidates.extend([
        windows / "arial.ttf",
        windows / "segoeui.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    ])
    return candidates


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _font_candidates(bold=bold):
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    ellipsis = "…"
    candidate = text
    while candidate and draw.textlength(candidate + ellipsis, font=font) > max_width:
        candidate = candidate[:-1]
    return (candidate.rstrip() + ellipsis) if candidate else ellipsis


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
    return (int(raw[0] - padding_x), int(raw[1] - padding_y), int(raw[2] + padding_x), int(raw[3] + padding_y))


def _intersects(box: tuple[int, int, int, int], occupied: Iterable[tuple[int, int, int, int]]) -> bool:
    left, top, right, bottom = box
    if left < 4 or top < 4 or right > CARD_WIDTH - 4 or bottom > CARD_HEIGHT - 4:
        return True
    for other in occupied:
        if not (right < other[0] or left > other[2] or bottom < other[1] or top > other[3]):
            return True
    return False


def _normalize_yesno(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    lowered = text.casefold()
    if lowered in {"sì", "si", "yes", "y", "true"}:
        return "Si"
    if lowered in {"no", "n", "false"}:
        return "No"
    return text


def _civic_only(address: str, street: str) -> str:
    address = (address or "").strip()
    street = (street or "").strip()
    if street and address.casefold().startswith(street.casefold()):
        civic = address[len(street):].strip(" ,-")
        if civic:
            return civic
    parts = address.split()
    return parts[-1] if parts else address


@lru_cache(maxsize=2)
def _cached_readonly_workbook(path: str):
    # L'Excel V16 contiene 212 fogli territoriali: aprirlo per ogni scheda
    # rallenta in modo significativo la stampa. Una sola apertura per run.
    from openpyxl import load_workbook
    return load_workbook(path, read_only=True, data_only=True)


def _territory_rows_from_workbook(workbook_path: Path | None, territory: int, fallback_points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if workbook_path and workbook_path.is_file():
        wb = _cached_readonly_workbook(str(workbook_path.resolve()))
        sheet_name = f"Territorio {territory:03d}"
        if sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            headers = [str(v or "").strip() for v in next(ws.iter_rows(min_row=1, max_row=1, values_only=True))]
            index = {name: i for i, name in enumerate(headers)}
            rows = []
            for row in ws.iter_rows(min_row=2, values_only=True):
                if not row or len(row) <= index.get("Ordine", 0) or row[index.get("Ordine", 0)] is None:
                    continue
                address = str(row[index.get("Indirizzo completo", 4)] or "").strip()
                families = int(row[index.get("N. famiglie", 5)] or 0)
                portiere = _normalize_yesno(row[index.get("Portiere", 6)] if index.get("Portiere", 6) < len(row) else "")
                rows.append({
                    "address": address,
                    "families": families,
                    "portiere": portiere,
                    "citofoni": "",
                })
            if rows:
                return rows
    return [
        {
            "address": str(point.get("address") or "").strip(),
            "families": int(point.get("families", 0) or 0),
            "portiere": _normalize_yesno(point.get("portiere")),
            "citofoni": "",
        }
        for point in fallback_points
    ]


def _render_front_table(rows: list[dict[str, Any]], territory: int, congregation_name: str) -> Image.Image:
    canvas = Image.new("RGB", (CARD_WIDTH, CARD_HEIGHT), (243, 243, 243))
    draw = ImageDraw.Draw(canvas)

    title_font = _load_font(34, bold=True)
    subtitle_font = _load_font(22, bold=True)
    header_font = _load_font(19, bold=True)

    n = len(rows)
    if n <= 12:
        row_font_size, row_height = 18, 33
    elif n <= 18:
        row_font_size, row_height = 16, 28
    elif n <= 24:
        row_font_size, row_height = 14, 24
    else:
        row_font_size, row_height = 13, 20
    row_font = _load_font(row_font_size)
    row_bold = _load_font(row_font_size, bold=True)
    small_font = _load_font(max(11, row_font_size - 1))

    draw.text((CARD_WIDTH / 2, 52), f"Congregazione {congregation_name}", font=title_font, fill=TEXT_DARK, anchor="mm")
    draw.text((CARD_WIDTH / 2, 92), f"Territorio N.{territory}", font=subtitle_font, fill=TEXT_DARK, anchor="mm")

    # I territori con più di 21 civici non possono essere stampati in una
    # singola tabella verticale: 22 o più righe rischiano di uscire dal bordo.
    # Per mantenere tutti i civici nella stessa scheda, usa due tabelle affiancate.
    if n > 21:
        import math as _math
        mid = _math.ceil(n / 2)
        groups = (rows[:mid], rows[mid:])
        table_top, header_h, table_width, gap, row_h = 145, 50, 418, 20, 22
        header_small = _load_font(14, bold=True)
        font_small = _load_font(13)
        font_fam = _load_font(13, bold=True)
        for group_index, group in enumerate(groups):
            left = 84 + group_index * (table_width + gap)
            right = left + table_width
            split1 = left + 257
            split2 = left + 335
            bottom = table_top + header_h + row_h * len(group)
            draw.rectangle((left, table_top, right, table_top + header_h), fill=BLUE_HEADER)
            draw.rectangle((left, table_top, right, bottom), outline=BORDER, width=1)
            for x in (split1, split2):
                draw.line((x, table_top, x, bottom), fill=(79, 94, 128), width=1)
            draw.line((left, table_top + header_h, right, table_top + header_h), fill=BORDER, width=1)
            draw.text((left + 8, table_top + header_h / 2), "INDIRIZZO", font=header_small, fill=WHITE, anchor="lm")
            draw.text(((split1 + split2) / 2, table_top + header_h / 2), "FAM.", font=header_small, fill=WHITE, anchor="mm")
            draw.text(((split2 + right) / 2, table_top + header_h / 2), "PORT.", font=header_small, fill=WHITE, anchor="mm")
            y = table_top + header_h
            for record in group:
                draw.line((left, y + row_h, right, y + row_h), fill=BORDER, width=1)
                address = _fit_text(draw, str(record["address"]), font_small, 241)
                draw.text((left + 8, y + row_h / 2), address, font=font_small, fill=TEXT_DARK, anchor="lm")
                draw.text(((split1 + split2) / 2, y + row_h / 2), str(int(record["families"])), font=font_fam, fill=TEXT_DARK, anchor="mm")
                draw.text(((split2 + right) / 2, y + row_h / 2), _normalize_yesno(record.get("portiere")), font=font_small, fill=TEXT_DARK, anchor="mm")
                y += row_h
        return canvas

    table_left = 84
    table_top = 145
    table_width = CARD_WIDTH - 168
    header_h = 58
    body_h = max(row_height * n, 42)
    table_bottom = table_top + header_h + body_h

    # Requested style: remove CITOFONI and remove Totale.
    w_addr = int(table_width * 0.52)
    w_fam = int(table_width * 0.20)
    w_port = table_width - w_addr - w_fam
    x1 = table_left + w_addr
    x2 = x1 + w_fam

    draw.rectangle((table_left, table_top, table_left + table_width, table_top + header_h), fill=BLUE_HEADER)
    draw.rectangle((table_left, table_top, table_left + table_width, table_bottom), outline=BORDER, width=1)
    for x in (x1, x2):
        draw.line((x, table_top, x, table_bottom), fill=(79, 94, 128), width=1)
    draw.line((table_left, table_top + header_h, table_left + table_width, table_top + header_h), fill=BORDER, width=1)

    headers = [
        (table_left + 26, "INDIRIZZO", "la"),
        (x1 + w_fam / 2, "FAMIGLIE", "ma"),
        (x2 + w_port / 2, "PORTIERE", "ma"),
    ]
    for x, label, anchor in headers:
        draw.text((x, table_top + header_h / 2), label, font=header_font, fill=WHITE, anchor=anchor)

    y = table_top + header_h
    for row in rows:
        next_y = y + row_height
        draw.line((table_left, next_y, table_left + table_width, next_y), fill=BORDER, width=1)
        address = _fit_text(draw, str(row["address"]), row_font, w_addr - 28)
        fam = str(int(row["families"]))
        port = _normalize_yesno(row.get("portiere"))
        draw.text((table_left + 26, y + row_height / 2), address, font=row_font, fill=TEXT_DARK, anchor="lm")
        draw.text((x1 + w_fam / 2, y + row_height / 2), fam, font=row_bold, fill=TEXT_DARK, anchor="mm")
        draw.text((x2 + w_port / 2, y + row_height / 2), port, font=small_font if row_font_size <= 13 else row_font, fill=TEXT_DARK, anchor="mm")
        y = next_y
    return canvas


def _point_layout(points: list[dict[str, Any]], zoom: int, left: float, top: float) -> list[tuple[dict[str, Any], float, float]]:
    grouped: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
    for p in points:
        grouped[(float(p["lat"]), float(p["lon"]))].append(p)
    result: list[tuple[dict[str, Any], float, float]] = []
    for (lat, lon), group in grouped.items():
        wx, wy = _latlon_to_world(lat, lon, zoom)
        base_x = wx - left
        base_y = wy - top
        if len(group) == 1:
            result.append((group[0], base_x, base_y))
            continue
        spacing = 16
        start = -((len(group) - 1) * spacing) / 2
        for idx, point in enumerate(group):
            result.append((point, base_x + start + idx * spacing, base_y))
    return result


def _draw_map_header(draw: ImageDraw.ImageDraw, territory: int, points: list[dict[str, Any]]) -> None:
    draw.rectangle((0, 0, CARD_WIDTH, 64), fill=RED_BAR)
    title_font = _load_font(18, bold=True)
    subtitle_font = _load_font(14)
    streets: list[str] = []
    seen: set[str] = set()
    for point in points:
        street = str(point.get("street") or "").strip()
        if street and street not in seen:
            seen.add(street)
            streets.append(street)
    subtitle = " · ".join(streets) if streets else "Indirizzi del territorio"
    subtitle = subtitle[:120]
    draw.text((CARD_WIDTH / 2, 22), f"Territorio N° {territory}", font=title_font, fill=WHITE, anchor="mm")
    draw.text((CARD_WIDTH / 2, 49), subtitle, font=subtitle_font, fill=WHITE, anchor="mm")


def _draw_map_overlay(
    canvas: Image.Image,
    points: list[dict[str, Any]],
    territory: int,
    zoom: int,
    left: float,
    top: float,
    *,
    show_header: bool,
    show_markers: bool,
) -> None:
    draw = ImageDraw.Draw(canvas)
    if show_header:
        _draw_map_header(draw, territory, points)
    if show_markers:
        for _point, px, py in _point_layout(points, zoom, left, top):
            radius = 8
            draw.ellipse(
                [px - radius, py - radius, px + radius, py + radius],
                fill=MAP_MARKER_FILL,
                outline=MAP_MARKER_OUTLINE,
                width=3,
            )
    attribution_font = _load_font(11)
    txt = "© OpenStreetMap contributors"
    raw = draw.textbbox((CARD_WIDTH - 10, CARD_HEIGHT - 8), txt, font=attribution_font, anchor="rs")
    box = (raw[0] - 4, raw[1] - 2, raw[2] + 4, raw[3] + 2)
    draw.rounded_rectangle(box, radius=4, fill=(255, 255, 255), outline=(215, 215, 215), width=1)
    draw.text((CARD_WIDTH - 10, CARD_HEIGHT - 8), txt, font=attribution_font, fill=TEXT_MUTED, anchor="rs")


def _render_map_image(
    points: list[dict[str, Any]],
    territory: int,
    *,
    tile_cache_dir: Path,
    show_header: bool,
    show_markers: bool,
) -> tuple[Image.Image, int]:
    zoom = _choose_zoom(points)
    left, top, right, bottom = _viewport(points, zoom)
    tx0, ty0 = int(math.floor(left / TILE_SIZE)), int(math.floor(top / TILE_SIZE))
    tx1, ty1 = int(math.floor((right - 1) / TILE_SIZE)), int(math.floor((bottom - 1) / TILE_SIZE))
    canvas = Image.new("RGB", (CARD_WIDTH, CARD_HEIGHT), (246, 247, 249))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            tile = _fetch_tile(tile_cache_dir, zoom, tx, ty)
            px = int(round(tx * TILE_SIZE - left))
            py = int(round(ty * TILE_SIZE - top))
            canvas.paste(tile, (px, py))
    _draw_map_overlay(canvas, points, territory, zoom, left, top, show_header=show_header, show_markers=show_markers)
    return canvas, zoom
def _remove_stale_cards(destination: Path) -> None:
    for pattern in ("territorio_*_front.png", "territorio_*_front.jpg", "territorio_*_back.png", "territorio_*_back.jpg", "territorio_*_map_blank.png", "territorio_*_map_blank.jpg"):
        for path in destination.glob(pattern):
            path.unlink()


def export_static_osm_card_bundle(
    map_payload: dict[str, Any],
    destination: Path,
    *,
    tile_cache_dir: Path,
    render_jpg: bool = False,
    render_backs: bool = True,
    workbook_path: Path | None = None,
    congregation_name: str = "",
    render_blank_maps: bool = True,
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
        front_path = destination / f"territorio_{territory:03d}_front.png"
        if fatal_fetch_error is not None:
            diagnostics.append({"territory": territory, "error": f"Saltato dopo errore iniziale tile OSM: {fatal_fetch_error}"})
            continue
        try:
            rows = _territory_rows_from_workbook(workbook_path, territory, points)
            front = _render_front_table(rows, territory, congregation_name)
            front.save(front_path, format="PNG")
            item: dict[str, Any] = {
                "territory": territory,
                "families": sum(int(point.get("families", 0)) for point in points),
                "units": len(points),
                "front_png": front_path.name,
                "front_png_sha256": sha256_file(front_path),
            }
            if render_backs:
                back_path = destination / f"territorio_{territory:03d}_back.png"
                back, zoom = _render_map_image(points, territory, tile_cache_dir=tile_cache_dir, show_header=True, show_markers=True)
                back.save(back_path, format="PNG")
                item["back_png"] = back_path.name
                item["back_png_sha256"] = sha256_file(back_path)
                item["zoom"] = zoom
                if render_blank_maps:
                    blank_path = destination / f"territorio_{territory:03d}_map_blank.png"
                    blank_map, _ = _render_map_image(points, territory, tile_cache_dir=tile_cache_dir, show_header=False, show_markers=False)
                    blank_map.save(blank_path, format="PNG")
                    item["blank_map_png"] = blank_path.name
                    item["blank_map_png_sha256"] = sha256_file(blank_path)
            if render_jpg:
                front_jpg = destination / f"territorio_{territory:03d}_front.jpg"
                front.convert("RGB").save(front_jpg, format="JPEG", quality=92, optimize=True)
                item["front_jpg"] = front_jpg.name
                item["front_jpg_sha256"] = sha256_file(front_jpg)
                if render_backs:
                    back_jpg = destination / f"territorio_{territory:03d}_back.jpg"
                    back.convert("RGB").save(back_jpg, format="JPEG", quality=92, optimize=True)
                    item["back_jpg"] = back_jpg.name
                    item["back_jpg_sha256"] = sha256_file(back_jpg)
                    if render_blank_maps:
                        blank_jpg = destination / f"territorio_{territory:03d}_map_blank.jpg"
                        blank_map.convert("RGB").save(blank_jpg, format="JPEG", quality=92, optimize=True)
                        item["blank_map_jpg"] = blank_jpg.name
                        item["blank_map_jpg_sha256"] = sha256_file(blank_jpg)
            items.append(item)
            if len(items) == 1 or len(items) % 10 == 0 or len(items) == len(territories):
                print(f"Cartine generate: {len(items)}/{len(territories)}", flush=True)
        except TileFetchError as exc:  # pragma: no cover
            fatal_fetch_error = str(exc)
            diagnostics.append({"territory": territory, "error": fatal_fetch_error})
        except Exception as exc:  # pragma: no cover
            diagnostics.append({"territory": territory, "error": str(exc)})
    manifest = {
        "schema_version": 4,
        "style": "table_front_map_back_blankmap_cards",
        "front_design": "sample_table_style_no_citofoni_no_total",
        "back_design": "clean_osm_map_with_plain_markers_and_header",
        "blank_map_design": "plain_osm_crop_without_header_or_markers",
        "backs_enabled": render_backs,
        "blank_maps_enabled": render_blank_maps,
        "count": len(items),
        "errors": diagnostics,
        "items": items,
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    return manifest
