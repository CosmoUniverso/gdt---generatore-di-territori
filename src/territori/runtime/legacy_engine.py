#!/usr/bin/env python3
"""
Generatore di territori pedonali V13 con rifinitura territoriale ricorsiva.

Obiettivo principale:
- correggere e validare la geografia PRIMA del clustering;
- rispettare 120-180 famiglie quando matematicamente e geograficamente possibile;
- mantenere coese le zone naturali (modalità zone-aware);
- non inventare distanze per coppie OSM non calcolate;
- non perdere o deduplicare silenziosamente famiglie.

La logica specifica di un censimento vive in un JSON esterno. Senza JSON il
motore resta generale e usa regole conservative; con il file di configurazione
una configurazione esterna può fornire regole locali.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import sqlite3
import sys
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import networkx as nx
import numpy as np
import pandas as pd
import requests
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial import Voronoi
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors, radius_neighbors_graph

VERSION = "13.0.2-alpha"
SCRIPT_DIR = Path(__file__).resolve().parent


@dataclass
class Settings:
    min_families: int = 120
    max_families: int = 180
    target_families: int = 150
    city: str = ""
    country: str = "Italia"
    zone_mode: str = "soft"  # soft | strict | ignore
    zone_component_radius_m: float = 1000.0
    fallback_component_radius_m: float = 500.0
    component_merge_max_m: float = 1800.0
    graph_bridge_max_m: float = 350.0
    dijkstra_cutoff_m: float = 4200.0
    max_walking_diameter_m: float = 2800.0
    max_route_m: float = 3000.0
    max_straight_diameter_m: float = 3000.0
    same_street_direct_limit_m: float = 900.0
    close_same_zone_limit_m: float = 180.0
    connector_cap_m: float = 90.0
    suspicious_street_outlier_m: float = 2000.0
    seed: int = 20261212
    tomtom_key: str = ""
    nominatim_email: str = ""
    allow_online_geocoding: bool = False
    allow_suspicious: bool = False
    strict_topology: bool = False


@dataclass
class Config:
    name: str = "Generico"
    street_aliases: dict[str, str] = field(default_factory=dict)
    manual_coordinates: dict[str, tuple[float, float]] = field(default_factory=dict)
    locked_zones: set[str] = field(default_factory=set)
    component_merges: list[dict[str, Any]] = field(default_factory=list)
    borrow_rules: list[dict[str, Any]] = field(default_factory=list)
    satellite_donor_preferences: dict[str, list[str]] = field(default_factory=dict)
    special_territories: list[dict[str, Any]] = field(default_factory=list)
    forced_address_attachments: list[dict[str, Any]] = field(default_factory=list)
    service_bbox: tuple[float, float, float, float] | None = None


@dataclass
class WalkingModel:
    distances_m: np.ndarray
    actual_routes: np.ndarray
    connector_m: np.ndarray
    graph_source: str
    address_hash: str
    audit: list[str] = field(default_factory=list)


@dataclass
class GenerationResult:
    data: pd.DataFrame
    groups: list[list[int]]
    group_blocks: list[str]
    model: WalkingModel
    corrections: list[dict[str, Any]]
    duplicate_audit: list[dict[str, Any]]
    geocode_audit: list[dict[str, Any]]
    planning_audit: list[dict[str, Any]]
    warnings: list[str]
    stats: dict[str, Any]


def norm(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii").casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def display_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def civic_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    # Excel può trasformare un civico numerico in una data quando la cella ha
    # accidentalmente un formato data. Il seriale 2 diventa 1900-01-02: in un
    # campo Civico va recuperato come "2", non serializzato come timestamp.
    if isinstance(value, (pd.Timestamp, datetime, date)):
        if int(value.year) == 1900 and int(value.month) == 1:
            return str(int(value.day))
        return display_text(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return display_text(value)


def civic_number(value: object) -> int:
    match = re.search(r"\d+", display_text(value))
    return int(match.group()) if match else 0


def yes_porter(value: object) -> bool:
    return norm(value) in {"si", "s", "yes", "true", "1", "x"}


def zones_key(value: object) -> tuple[int, str]:
    text = display_text(value)
    nums = re.findall(r"\d+", text)
    return (int(nums[0]) if nums else 9999, text)


def feasible_total(total: int, settings: Settings) -> bool:
    if total <= 0:
        return False
    return math.ceil(total / settings.max_families) <= math.floor(total / settings.min_families)


def candidate_group_counts(total: int, settings: Settings) -> list[int]:
    lo = math.ceil(total / settings.max_families)
    hi = math.floor(total / settings.min_families)
    if lo > hi:
        return []
    return sorted(
        range(lo, hi + 1),
        key=lambda k: (abs(total / k - settings.target_families) + 2.0 * k, k),
    )


def load_config(path: Path | None) -> Config:
    if path is None:
        return Config()
    raw = json.loads(path.read_text(encoding="utf-8"))
    aliases = {norm(k): display_text(v) for k, v in raw.get("street_aliases", {}).items()}
    manual: dict[str, tuple[float, float]] = {}
    for key, value in raw.get("manual_coordinates", {}).items():
        if isinstance(value, dict):
            manual[norm(key)] = (float(value["lat"]), float(value["lon"]))
        else:
            manual[norm(key)] = (float(value[0]), float(value[1]))
    bbox = raw.get("service_bbox")
    service_bbox = None
    if bbox:
        service_bbox = (
            float(bbox["min_lat"]), float(bbox["max_lat"]),
            float(bbox["min_lon"]), float(bbox["max_lon"]),
        )
    return Config(
        name=display_text(raw.get("name", path.stem)),
        street_aliases=aliases,
        manual_coordinates=manual,
        locked_zones={display_text(v) for v in raw.get("locked_zones", [])},
        component_merges=list(raw.get("component_merges", [])),
        borrow_rules=list(raw.get("borrow_rules", [])),
        satellite_donor_preferences={display_text(k): [display_text(v) for v in vals]
                                     for k, vals in raw.get("satellite_donor_preferences", {}).items()},
        special_territories=list(raw.get("special_territories", [])),
        forced_address_attachments=list(raw.get("forced_address_attachments", [])),
        service_bbox=service_bbox,
    )


COLUMN_ALIASES = {
    "indirizzo completo": "Indirizzo completo",
    "indirizzo": "Indirizzo completo",
    "n famiglie": "N. famiglie",
    "n famiglia": "N. famiglie",
    "numero famiglie": "N. famiglie",
    "portiere": "Portiere",
    "zona": "Zona",
    "via": "Via",
    "civico": "Civico",
    "note": "Note",
    "lat": "lat",
    "latitude": "lat",
    "latitudine": "lat",
    "lon": "lon",
    "lng": "lon",
    "longitude": "lon",
    "longitudine": "lon",
}


def resolve_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for column in df.columns:
        key = norm(column)
        if key in COLUMN_ALIASES:
            rename[column] = COLUMN_ALIASES[key]
    df = df.rename(columns=rename)
    required = ["Indirizzo completo", "N. famiglie", "Portiere", "Zona"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Colonne obbligatorie mancanti: " + ", ".join(missing))
    return df


def split_address(address: str) -> tuple[str, str]:
    text = display_text(address)
    match = re.match(r"^(.*?)(?:\s+(\d.*))?$", text)
    if not match:
        return text, ""
    return display_text(match.group(1)), display_text(match.group(2))


def combine_unique(values: Iterable[object]) -> str:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = display_text(value)
        key = norm(text)
        if key and key not in seen:
            seen.add(key)
            out.append(text)
    return " | ".join(out)


def prepare_input(
    input_path: Path,
    sheet_name: str,
    config: Config,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[str]]:
    raw = pd.read_excel(input_path, sheet_name=sheet_name)
    raw = resolve_columns(raw).copy()
    raw["_source_row"] = np.arange(2, len(raw) + 2)
    for optional in ("Via", "Civico", "Note", "Unità territoriale", "Indirizzo geocodifica"):
        if optional not in raw.columns:
            raw[optional] = ""
    raw["N. famiglie"] = pd.to_numeric(raw["N. famiglie"], errors="coerce")
    address = raw["Indirizzo completo"].fillna("").astype(str).str.strip()
    valid = address.ne("") & address.str.upper().ne("#REF!") & raw["N. famiglie"].gt(0)
    warnings: list[str] = []
    invalid_rows = raw.loc[~valid, ["_source_row", "Indirizzo completo", "N. famiglie"]]
    for _, row in invalid_rows.head(80).iterrows():
        warnings.append(
            f"Riga Excel {int(row['_source_row'])} esclusa: indirizzo o famiglie non validi "
            f"({display_text(row['Indirizzo completo'])!r}, {row['N. famiglie']!r})."
        )
    df = raw.loc[valid].copy()
    df["N. famiglie"] = df["N. famiglie"].round().astype(int)
    df["Via originale"] = df["Via"].map(display_text)
    df["Indirizzo originale"] = df["Indirizzo completo"].map(display_text)
    df["Civico"] = df["Civico"].map(civic_text)

    corrections: list[dict[str, Any]] = []
    corrected_streets: list[str] = []
    corrected_addresses: list[str] = []
    geocoding_addresses: list[str] = []
    normalized_units: list[str] = []
    for _, row in df.iterrows():
        original_street = display_text(row["Via"])
        original_address = display_text(row["Indirizzo completo"])
        original_geocoding_address = display_text(row.get("Indirizzo geocodifica", "")) or original_address
        unit = display_text(row.get("Unità territoriale", ""))
        parsed_street, parsed_civic = split_address(original_geocoding_address)
        street_source = original_street or parsed_street
        corrected_street = config.street_aliases.get(norm(street_source), street_source)
        civic = civic_text(row["Civico"]) or parsed_civic
        corrected_geocoding_address = display_text(f"{corrected_street} {civic}")
        corrected_address = display_text(
            f"{corrected_geocoding_address} — {unit}" if unit else corrected_geocoding_address
        )
        corrected_streets.append(corrected_street)
        corrected_addresses.append(corrected_address)
        geocoding_addresses.append(corrected_geocoding_address)
        normalized_units.append(unit)
        if norm(corrected_street) != norm(original_street) or norm(corrected_address) != norm(original_address):
            corrections.append({
                "Riga Excel": int(row["_source_row"]),
                "Via originale": original_street,
                "Via corretta": corrected_street,
                "Indirizzo originale": original_address,
                "Indirizzo corretto": corrected_address,
                "Motivo": "Alias esplicito/configurazione V13" if norm(corrected_street) != norm(street_source) else "Ricostruzione coerente Via + Civico + unità territoriale",
            })
    df["Via"] = corrected_streets
    df["Indirizzo completo"] = corrected_addresses
    df["Indirizzo geocodifica"] = geocoding_addresses
    df["Unità territoriale"] = normalized_units
    df["Zona"] = df["Zona"].map(display_text)
    df["Portiere"] = df["Portiere"].map(display_text)
    df["Note"] = df["Note"].map(display_text)
    df["_address_norm"] = df["Indirizzo completo"].map(norm)
    df["_zone_norm"] = df["Zona"].map(norm)

    has_coords = "lat" in df.columns and "lon" in df.columns
    aggregations: dict[str, Any] = {
        "Via": "first",
        "Civico": "first",
        "Indirizzo completo": "first",
        "Indirizzo geocodifica": "first",
        "Unità territoriale": "first",
        "Indirizzo originale": combine_unique,
        "Via originale": combine_unique,
        "N. famiglie": "sum",
        "Portiere": lambda values: "Sì" if any(yes_porter(v) for v in values) else "No",
        "Zona": "first",
        "Note": combine_unique,
        "_source_row": lambda values: ",".join(str(int(v)) for v in values),
    }
    if has_coords:
        aggregations["lat"] = "median"
        aggregations["lon"] = "median"
    before_merge = len(df)
    merged = df.groupby(["_address_norm", "_zone_norm"], as_index=False, sort=False).agg(aggregations)
    merged["N. famiglie"] = merged["N. famiglie"].astype(int)
    merged["_address_norm"] = merged["Indirizzo completo"].map(norm)
    merged["_zone_norm"] = merged["Zona"].map(norm)
    merged = merged.reset_index(drop=True)

    duplicate_audit: list[dict[str, Any]] = []
    for address_key, group in merged.groupby("_address_norm", sort=False):
        if group["_zone_norm"].nunique() <= 1:
            continue
        family_values = sorted(set(group["N. famiglie"].astype(int)))
        duplicate_audit.append({
            "Indirizzo": group["Indirizzo completo"].iloc[0],
            "Zone": " | ".join(group["Zona"].tolist()),
            "Famiglie per zona": " | ".join(str(int(v)) for v in group["N. famiglie"]),
            "Totale se mantenute": int(group["N. famiglie"].sum()),
            "Esito": "Possibile duplicato identico" if len(family_values) == 1 else "Conflitto tra zone",
            "Azione V13": "Mantenuto: nessuna cancellazione automatica",
        })

    stats = {
        "rows_input": int(len(raw)),
        "rows_valid_before_merge": int(valid.sum()),
        "rows_after_merge": int(len(merged)),
        "duplicates_merged_same_zone": int(before_merge - len(merged)),
        "families_valid": int(merged["N. famiglie"].sum()),
        "invalid_rows": int((~valid).sum()),
        "cross_zone_duplicate_addresses": int(len(duplicate_audit)),
    }
    return merged, corrections, duplicate_audit, stats, warnings


def load_sqlite_cache(path: Path | None) -> dict[str, tuple[float, float, str, str]]:
    result: dict[str, tuple[float, float, str, str]] = {}
    if path is None or not path.exists():
        return result
    connection = sqlite3.connect(path)
    try:
        rows = connection.execute(
            "SELECT cache_key, query_text, lat, lon, provider, ok, detail FROM geocode_cache"
        ).fetchall()
    finally:
        connection.close()
    for cache_key, query_text, lat, lon, provider, ok, detail in rows:
        if not ok or lat is None or lon is None:
            continue
        key = norm(str(cache_key).split("|")[0])
        result[key] = (float(lat), float(lon), display_text(provider), display_text(detail))
        result.setdefault(norm(query_text.split(",")[0]), result[key])
    return result


def save_coordinate_cache(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    with connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS geocode_cache (
                cache_key TEXT PRIMARY KEY, query_text TEXT NOT NULL,
                lat REAL, lon REAL, provider TEXT NOT NULL,
                ok INTEGER NOT NULL, detail TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL
            )"""
        )
        for _, row in df.iterrows():
            geocoding_address = display_text(row.get("Indirizzo geocodifica", "")) or display_text(row["Indirizzo completo"])
            key = f"{norm(geocoding_address)}|{norm(row['Zona'])}"
            connection.execute(
                """INSERT INTO geocode_cache(cache_key, query_text, lat, lon, provider, ok, detail, updated_at)
                   VALUES(?,?,?,?,?,?,?,datetime('now'))
                   ON CONFLICT(cache_key) DO UPDATE SET query_text=excluded.query_text,
                   lat=excluded.lat, lon=excluded.lon, provider=excluded.provider,
                   ok=excluded.ok, detail=excluded.detail, updated_at=excluded.updated_at""",
                (key, geocoding_address, float(row["lat"]), float(row["lon"]),
                 display_text(row.get("Geocodifica", "V13")), 1, display_text(row.get("Dettaglio geocodifica", ""))),
            )
    connection.close()


def geocode_online(address: str, settings: Settings) -> tuple[float, float, str, str] | None:
    query = f"{address}, {settings.city}, {settings.country}"
    if settings.tomtom_key:
        url = "https://api.tomtom.com/search/2/geocode/" + requests.utils.quote(query, safe="") + ".json"
        try:
            response = requests.get(url, params={"key": settings.tomtom_key, "limit": 1}, timeout=25)
            response.raise_for_status()
            results = response.json().get("results", [])
            if results:
                pos = results[0]["position"]
                return float(pos["lat"]), float(pos["lon"]), "TomTom/V13", "online"
        except Exception:
            pass
    if settings.nominatim_email:
        try:
            response = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": query, "format": "jsonv2", "limit": 1, "email": settings.nominatim_email},
                headers={"User-Agent": f"territori-v12/1.0 ({settings.nominatim_email})"},
                timeout=30,
            )
            response.raise_for_status()
            results = response.json()
            if results:
                time.sleep(1.05)
                return float(results[0]["lat"]), float(results[0]["lon"]), "Nominatim/V13", "online"
        except Exception:
            pass
    return None


def assign_coordinates(
    df: pd.DataFrame,
    config: Config,
    settings: Settings,
    seed_cache_path: Path | None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str]]:
    result = df.copy()
    cache = load_sqlite_cache(seed_cache_path)
    lat_values: list[float] = []
    lon_values: list[float] = []
    providers: list[str] = []
    details: list[str] = []
    audit: list[dict[str, Any]] = []
    warnings: list[str] = []

    has_input_coords = "lat" in result.columns and "lon" in result.columns
    for _, row in result.iterrows():
        display_address = display_text(row["Indirizzo completo"])
        address = display_text(row.get("Indirizzo geocodifica", "")) or display_address
        manual = config.manual_coordinates.get(norm(address)) or config.manual_coordinates.get(norm(display_address))
        lat: float | None = None
        lon: float | None = None
        provider = ""
        detail = ""
        action = ""
        if manual is not None:
            lat, lon = manual
            provider = "CONFIG/V13 verificato"
            detail = "Coordinate manuali esplicite"
            action = "Sovrascrittura configurata"
        elif has_input_coords and pd.notna(row.get("lat")) and pd.notna(row.get("lon")):
            lat, lon = float(row["lat"]), float(row["lon"])
            provider = "Excel"
            detail = "Coordinate fornite nel file"
            action = "Usate coordinate Excel"
        else:
            cached = cache.get(norm(row.get("Indirizzo originale", ""))) or cache.get(norm(address))
            if cached is not None:
                lat, lon, provider, detail = cached
                action = "Riutilizzata cache precedente"
            elif settings.allow_online_geocoding:
                online = geocode_online(address, settings)
                if online is not None:
                    lat, lon, provider, detail = online
                    action = "Geocodificato online"
        if lat is None or lon is None:
            lat_values.append(np.nan)
            lon_values.append(np.nan)
            providers.append("NON RISOLTO")
            details.append("")
            audit.append({"Indirizzo": display_address, "Indirizzo geocodifica": address, "Zona": row["Zona"], "Azione": "NON RISOLTO", "Lat": "", "Lon": "", "Provider": ""})
            continue
        if config.service_bbox:
            min_lat, max_lat, min_lon, max_lon = config.service_bbox
            if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
                warnings.append(f"Coordinate fuori area configurata: {display_address} -> {lat:.6f}, {lon:.6f}")
        lat_values.append(lat)
        lon_values.append(lon)
        providers.append(provider)
        details.append(detail)
        audit.append({"Indirizzo": display_address, "Indirizzo geocodifica": address, "Zona": row["Zona"], "Azione": action, "Lat": lat, "Lon": lon, "Provider": provider})

    result["lat"] = lat_values
    result["lon"] = lon_values
    result["Geocodifica"] = providers
    result["Dettaglio geocodifica"] = details
    unresolved = result[result["lat"].isna() | result["lon"].isna()]
    if not unresolved.empty:
        sample = ", ".join(unresolved["Indirizzo completo"].head(12))
        raise RuntimeError(
            f"{len(unresolved)} indirizzi senza coordinate. La V13 si ferma prima del clustering. "
            f"Esempi: {sample}"
        )
    return result, audit, warnings


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _update_address_hash(
    digest: Any,
    df: pd.DataFrame,
    graph_path: Path,
    settings_payload: dict[str, Any],
    config_path: Path | None,
) -> None:
    digest.update(f"v13.0|{graph_path.stat().st_size}|{file_sha256(graph_path)}".encode())
    digest.update(json.dumps(settings_payload, sort_keys=True, default=str).encode())
    if config_path and config_path.exists():
        digest.update(config_path.read_bytes())
    for _, row in df.iterrows():
        digest.update(
            f"{norm(row['Indirizzo completo'])}|{norm(row['Zona'])}|{row['lat']:.7f}|{row['lon']:.7f}\n".encode()
        )


def address_hash(df: pd.DataFrame, graph_path: Path, settings: Settings, config_path: Path | None) -> str:
    """Fingerprint portabile basato solo sui parametri che cambiano le distanze."""
    routing_settings = {
        "graph_bridge_max_m": settings.graph_bridge_max_m,
        "dijkstra_cutoff_m": settings.dijkstra_cutoff_m,
        "same_street_direct_limit_m": settings.same_street_direct_limit_m,
        "close_same_zone_limit_m": settings.close_same_zone_limit_m,
        "connector_cap_m": settings.connector_cap_m,
    }
    digest = hashlib.sha256()
    _update_address_hash(digest, df, graph_path, routing_settings, config_path)
    return digest.hexdigest()


def legacy_address_hash(
    df: pd.DataFrame,
    graph_path: Path,
    settings: Settings,
    config_path: Path | None,
) -> str:
    """Hash V13 alpha, mantenuto soltanto per riusare le cache già ricevute."""
    legacy_settings = dict(settings.__dict__)
    legacy_settings.pop("strict_topology", None)
    digest = hashlib.sha256()
    _update_address_hash(digest, df, graph_path, legacy_settings, config_path)
    return digest.hexdigest()


def projected_xy(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, float]:
    reference = math.radians(float(np.nanmean(lat)))
    return np.column_stack([lon * 111_320.0 * math.cos(reference), lat * 111_320.0]), reference


def detect_suspicious_coordinates(df: pd.DataFrame, settings: Settings) -> list[str]:
    """Individua coordinate isolate prima di costruire i territori.

    Il controllo è intenzionalmente conservativo: non corregge nulla da solo.
    Blocca l'esecuzione salvo --allow-suspicious, così una cache sbagliata non può
    produrre centinaia di territori apparentemente validi.
    """
    if len(df) < 3:
        return []
    xy = df[["_x", "_y"]].to_numpy(float)
    alerts: list[str] = []
    seen: set[tuple[int, str]] = set()

    # Civico isolato rispetto agli altri civici della stessa via.
    for street, indices in df.groupby(df["Via"].map(norm), sort=False).groups.items():
        idx = np.array(list(indices), dtype=int)
        if not street or len(idx) < 3:
            continue
        local = xy[idx]
        nn = NearestNeighbors(n_neighbors=2).fit(local).kneighbors(local, return_distance=True)[0][:, 1]
        typical = float(np.median(nn))
        threshold = max(settings.suspicious_street_outlier_m, 4.0 * max(typical, 1.0))
        for pos, distance in enumerate(nn):
            if distance <= threshold:
                continue
            row_index = int(idx[pos])
            key = (row_index, "via")
            if key in seen:
                continue
            seen.add(key)
            row = df.iloc[row_index]
            # Le coordinate manuali nel config sono decisioni esplicite già
            # verificate dall'operatore. Possono essere geograficamente lontane
            # dagli altri civici omonimi senza costituire un errore di geocoding.
            if norm(row.get("Geocodifica", "")).startswith("config v13 verificato"):
                continue
            alerts.append(
                f"Possibile coordinata errata: {row['Indirizzo completo']} ({row['Zona']}) "
                f"dista {distance / 1000:.2f} km dal civico più vicino della stessa via."
            )

    # Piccole isole dentro una zona altrimenti compatta: intercetta anche una via
    # intera geocodificata nella città sbagliata.
    for zone, indices in df.groupby("_zone_norm", sort=False).groups.items():
        idx = np.array(list(indices), dtype=int)
        if not zone or len(idx) < 8:
            continue
        local = xy[idx]
        adjacency = radius_neighbors_graph(local, radius=1000.0, mode="connectivity", include_self=True)
        count, labels = connected_components(adjacency, directed=False)
        if count <= 1:
            continue
        sizes = np.bincount(labels)
        largest_label = int(np.argmax(sizes))
        largest = local[labels == largest_label]
        nearest = NearestNeighbors(n_neighbors=1).fit(largest)
        for label, size in enumerate(sizes):
            if label == largest_label or size > max(4, int(round(len(idx) * 0.08))):
                continue
            positions = np.flatnonzero(labels == label)
            island_rows = [df.iloc[int(idx[p])] for p in positions]
            # Un'intera isola composta da coordinate manuali configurate è
            # intenzionale/verificata e non deve bloccare la rigenerazione.
            if island_rows and all(
                norm(row.get("Geocodifica", "")).startswith("config v13 verificato")
                for row in island_rows
            ):
                continue
            distances = nearest.kneighbors(local[positions], return_distance=True)[0][:, 0]
            gap = float(np.min(distances))
            if gap <= 2200.0:
                continue
            sample_rows = [display_text(df.iloc[int(idx[p])]["Indirizzo completo"]) for p in positions[:4]]
            alerts.append(
                f"Possibile isola geografica nella {df.iloc[int(idx[0])]['Zona']}: "
                f"{size} indirizzi a {gap / 1000:.2f} km dal nucleo della zona "
                f"({', '.join(sample_rows)})."
            )
    return alerts


def load_simple_graph(graph_path: Path) -> nx.Graph:
    multi = nx.read_graphml(graph_path)
    graph = nx.Graph()
    for node, data in multi.nodes(data=True):
        graph.add_node(node, x=float(data["x"]), y=float(data["y"]))
    for u, v, data in multi.edges(data=True):
        try:
            length = float(data.get("length", 1.0))
        except (TypeError, ValueError):
            length = 1.0
        if graph.has_edge(u, v):
            if length < graph[u][v]["length"]:
                graph[u][v]["length"] = length
        else:
            graph.add_edge(u, v, length=length, virtual=False)
    return graph


def bridge_graph_components(graph: nx.Graph, reference_lat_rad: float, max_gap_m: float) -> list[str]:
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    audit = [f"Grafo iniziale: {len(components)} componenti; principale={len(components[0]) if components else 0} nodi."]
    if len(components) <= 1:
        return audit
    giant = list(components[0])
    cos_lat = math.cos(reference_lat_rad)
    giant_xy = np.array([[graph.nodes[n]["x"] * 111_320 * cos_lat, graph.nodes[n]["y"] * 111_320] for n in giant])
    nearest = NearestNeighbors(n_neighbors=1).fit(giant_xy)
    bridges = 0
    for component in components[1:]:
        nodes = list(component)
        xy = np.array([[graph.nodes[n]["x"] * 111_320 * cos_lat, graph.nodes[n]["y"] * 111_320] for n in nodes])
        distances, indices = nearest.kneighbors(xy)
        row = int(np.argmin(distances[:, 0]))
        gap = float(distances[row, 0])
        if gap <= max_gap_m:
            graph.add_edge(nodes[row], giant[int(indices[row, 0])], length=gap, virtual=True)
            bridges += 1
    audit.append(f"Ponti pedonali virtuali brevi aggiunti: {bridges} (massimo {max_gap_m:.0f} m).")
    audit.append(f"Componenti residue: {nx.number_connected_components(graph)}.")
    return audit


def pairwise_euclidean(xy: np.ndarray) -> np.ndarray:
    diff = xy[:, None, :] - xy[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2)).astype(np.float32)


def build_walking_model(
    df: pd.DataFrame,
    graph_path: Path,
    cache_path: Path,
    settings: Settings,
    config_path: Path | None,
    refresh: bool,
) -> WalkingModel:
    expected_hash = address_hash(df, graph_path, settings, config_path)
    compatible_hashes = {
        expected_hash,
        legacy_address_hash(df, graph_path, settings, config_path),
    }
    if cache_path.exists() and not refresh:
        try:
            with np.load(cache_path, allow_pickle=False) as saved:
                saved_hash = str(saved["address_hash"].item())
                if saved_hash in compatible_hashes:
                    distances = saved["distances_m"].astype(np.float32)
                    actual = saved["actual_routes"].astype(bool)
                    connector = saved["connector_m"].astype(np.float32)
                    if distances.shape == (len(df), len(df)):
                        compatibility = "formato corrente" if saved_hash == expected_hash else "hash V13 alpha compatibile"
                        return WalkingModel(
                            distances,
                            actual,
                            connector,
                            str(graph_path),
                            expected_hash,
                            [f"Matrice pedonale V13 caricata dalla cache valida ({compatibility})."],
                        )
        except Exception:
            pass

    print(f"Caricamento rete pedonale: {graph_path}")
    graph = load_simple_graph(graph_path)
    lat = df["lat"].to_numpy(float)
    lon = df["lon"].to_numpy(float)
    xy, reference = projected_xy(lat, lon)
    audit = bridge_graph_components(graph, reference, settings.graph_bridge_max_m)
    nodes = list(graph.nodes)
    cos_lat = math.cos(reference)
    node_xy = np.array([[graph.nodes[n]["x"] * 111_320 * cos_lat, graph.nodes[n]["y"] * 111_320] for n in nodes])
    nearest = NearestNeighbors(n_neighbors=1).fit(node_xy)
    connector, nearest_indices = nearest.kneighbors(xy)
    connector = connector[:, 0].astype(np.float32)
    snapped = np.array([nodes[int(index)] for index in nearest_indices[:, 0]], dtype=object)
    audit.append(
        f"Aggancio civici al grafo: mediana {np.median(connector):.1f} m, "
        f"95° percentile {np.quantile(connector, .95):.1f} m, massimo {connector.max():.1f} m."
    )

    n = len(df)
    distances = np.full((n, n), np.inf, dtype=np.float32)
    actual = np.zeros((n, n), dtype=bool)
    np.fill_diagonal(distances, 0.0)
    np.fill_diagonal(actual, True)
    rows_by_node: dict[Any, list[int]] = defaultdict(list)
    for row_index, node in enumerate(snapped):
        rows_by_node[node].append(row_index)

    started = time.perf_counter()
    sources = list(rows_by_node)
    for position, source_node in enumerate(sources, start=1):
        lengths = nx.single_source_dijkstra_path_length(
            graph, source_node, cutoff=settings.dijkstra_cutoff_m, weight="length"
        )
        source_rows = rows_by_node[source_node]
        for target_node, network_distance in lengths.items():
            target_rows = rows_by_node.get(target_node)
            if not target_rows:
                continue
            for i in source_rows:
                left = float(network_distance) + min(float(connector[i]), settings.connector_cap_m)
                for j in target_rows:
                    total = left + min(float(connector[j]), settings.connector_cap_m)
                    if total < distances[i, j]:
                        distances[i, j] = total
                        distances[j, i] = total
                    actual[i, j] = True
                    actual[j, i] = True
        if position % 100 == 0 or position == len(sources):
            print(f"  Dijkstra locali: {position}/{len(sources)}")

    euclidean = pairwise_euclidean(xy)
    streets = df["Via"].map(norm).to_numpy()
    zones = df["Zona"].map(norm).to_numpy()
    same_street = streets[:, None] == streets[None, :]
    same_zone = zones[:, None] == zones[None, :]
    same_street_alt = euclidean * 1.18 + 25.0
    mask = same_street & (euclidean < settings.same_street_direct_limit_m)
    distances[mask] = np.minimum(distances[mask], same_street_alt[mask])
    close_alt = euclidean * 1.35 + 45.0
    close_mask = same_zone & (euclidean < settings.close_same_zone_limit_m) & (distances > close_alt * 2.5)
    distances[close_mask] = close_alt[close_mask]
    unreachable_close = (~np.isfinite(distances)) & (
        (same_street & (euclidean < 1200.0)) | (same_zone & (euclidean < 350.0))
    )
    distances[unreachable_close] = (euclidean * 1.45 + 60.0)[unreachable_close]
    np.fill_diagonal(distances, 0.0)
    coverage = float(np.isfinite(distances).mean())
    audit.append(f"Copertura matrice locale finita: {coverage * 100:.1f}%; nessuna penalità fittizia per coppie ignote.")
    audit.append(f"Calcolo matrice: {time.perf_counter() - started:.1f} s.")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        distances_m=distances,
        actual_routes=actual.astype(np.uint8),
        connector_m=connector,
        address_hash=np.array(expected_hash),
        version=np.array(VERSION),
    )
    return WalkingModel(distances, actual, connector, str(graph_path), expected_hash, audit)


def min_distance_between(a: Iterable[int], b: Iterable[int], model: WalkingModel, xy: np.ndarray) -> float:
    aa = list(a)
    bb = list(b)
    if not aa or not bb:
        return math.inf
    matrix = model.distances_m[np.ix_(aa, bb)]
    finite = matrix[np.isfinite(matrix)]
    if finite.size:
        return float(finite.min())
    delta = xy[aa][:, None, :] - xy[bb][None, :, :]
    return float(np.sqrt(np.sum(delta * delta, axis=2)).min() * 1.4)


def route_order(group: Sequence[int], model: WalkingModel) -> tuple[list[int], float]:
    ids = list(group)
    if len(ids) <= 1:
        return ids, 0.0
    matrix = model.distances_m[np.ix_(ids, ids)].astype(float)
    if not np.isfinite(matrix).all():
        return ids, math.inf
    best_order: list[int] | None = None
    best_length = math.inf
    starts = range(len(ids)) if len(ids) <= 14 else np.linspace(0, len(ids) - 1, 14, dtype=int)
    for start in starts:
        remaining = set(range(len(ids)))
        current = int(start)
        local_order = [current]
        remaining.remove(current)
        total = 0.0
        while remaining:
            nxt = min(remaining, key=lambda j: (matrix[current, j], j))
            total += float(matrix[current, nxt])
            current = nxt
            local_order.append(current)
            remaining.remove(current)
        # 2-opt aperto, poche iterazioni deterministiche
        improved = True
        loops = 0
        while improved and loops < 4:
            improved = False
            loops += 1
            for i in range(1, len(local_order) - 2):
                for j in range(i + 1, len(local_order) - 1):
                    a, b = local_order[i - 1], local_order[i]
                    c, d = local_order[j], local_order[j + 1]
                    old = matrix[a, b] + matrix[c, d]
                    new = matrix[a, c] + matrix[b, d]
                    if new + 1e-6 < old:
                        local_order[i:j + 1] = reversed(local_order[i:j + 1])
                        total += float(new - old)
                        improved = True
            if len(local_order) < 4:
                break
        if total < best_length:
            best_length = total
            best_order = local_order
    assert best_order is not None
    return [ids[i] for i in best_order], float(best_length)




def fast_route_length(group: Sequence[int], model: WalkingModel) -> float:
    ids = list(group)
    if len(ids) <= 1:
        return 0.0
    matrix = model.distances_m[np.ix_(ids, ids)].astype(float)
    if not np.isfinite(matrix).all():
        return math.inf
    starts = range(len(ids)) if len(ids) <= 8 else np.linspace(0, len(ids) - 1, 8, dtype=int)
    best = math.inf
    for start in starts:
        remaining = set(range(len(ids)))
        current = int(start)
        remaining.remove(current)
        total = 0.0
        while remaining:
            nxt = min(remaining, key=lambda j: (matrix[current, j], j))
            total += float(matrix[current, nxt])
            if total >= best:
                break
            current = nxt
            remaining.remove(current)
        best = min(best, total)
    return float(best)

def group_metrics(group: Sequence[int], weights: np.ndarray, xy: np.ndarray, model: WalkingModel) -> dict[str, Any]:
    ids = list(group)
    total = int(weights[ids].sum())
    order, route_m = route_order(ids, model)
    matrix = model.distances_m[np.ix_(ids, ids)]
    walking_diameter = float(matrix.max()) if np.isfinite(matrix).all() else math.inf
    if len(ids) <= 1:
        straight = 0.0
    else:
        diff = xy[ids][:, None, :] - xy[ids][None, :, :]
        straight = float(np.sqrt(np.sum(diff * diff, axis=2)).max())
    return {
        "total": total,
        "order": order,
        "route_m": route_m,
        "walking_diameter_m": walking_diameter,
        "straight_diameter_m": straight,
    }


def group_valid(group: Sequence[int], weights: np.ndarray, xy: np.ndarray, model: WalkingModel, settings: Settings, require_min: bool = True) -> bool:
    if not group:
        return False
    ids = list(group)
    total = int(weights[ids].sum())
    if total > settings.max_families:
        return False
    if require_min and total < settings.min_families:
        return False
    matrix = model.distances_m[np.ix_(ids, ids)]
    if not np.isfinite(matrix).all() or float(matrix.max()) > settings.max_walking_diameter_m + 1e-6:
        return False
    if len(ids) > 1:
        diff = xy[ids][:, None, :] - xy[ids][None, :, :]
        if float(np.sqrt(np.sum(diff * diff, axis=2)).max()) > settings.max_straight_diameter_m + 1e-6:
            return False
    return fast_route_length(ids, model) <= settings.max_route_m + 1e-6


def make_zone_components(df: pd.DataFrame, weights: np.ndarray, xy: np.ndarray, settings: Settings, locked_zones: set[str]) -> list[dict[str, Any]]:
    normal = weights <= settings.max_families
    components_out: list[dict[str, Any]] = []
    if settings.zone_mode == "ignore":
        groups = [("Tutta l'area", df[normal])]
    else:
        groups = list(df[normal].groupby("Zona", sort=False))
    for zone, group in groups:
        ids = group.index.to_numpy(int)
        if len(ids) == 1:
            labels = np.array([0])
        else:
            graph = radius_neighbors_graph(xy[ids], settings.zone_component_radius_m, mode="connectivity", include_self=True)
            labels = connected_components(graph, directed=False)[1]
        for label in sorted(set(labels)):
            members = set(map(int, ids[labels == label]))
            components_out.append({
                "id": len(components_out),
                "zones": {display_text(zone)},
                "members": members,
                "total": int(weights[list(members)].sum()),
                "locked": display_text(zone) in locked_zones,
                "label": display_text(zone),
                "origin": "componente geografica di zona",
            })
    return components_out


def selector_match(component: dict[str, Any], selector: dict[str, Any]) -> bool:
    zone = selector.get("zone")
    total = selector.get("total")
    if zone is not None and display_text(zone) not in component["zones"]:
        return False
    if total is not None and int(total) != int(component["total"]):
        return False
    return True


def merge_components(active: list[dict[str, Any]], items: list[dict[str, Any]], label: str, audit: list[dict[str, Any]]) -> dict[str, Any]:
    merged = {
        "id": 100000 + len(active) + len(audit),
        "zones": set().union(*(item["zones"] for item in items)),
        "members": set().union(*(item["members"] for item in items)),
        "total": sum(int(item["total"]) for item in items),
        "locked": any(item["locked"] for item in items),
        "label": label,
        "origin": "fusione componenti",
    }
    active[:] = [item for item in active if item not in items]
    active.append(merged)
    audit.append({
        "Azione": "Fusione componenti",
        "Dettaglio": " + ".join(f"{item['label']} ({item['total']})" for item in items),
        "Risultato": f"{label}: {merged['total']} famiglie",
    })
    return merged


def _component_rule_candidates(
    active: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    selector: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool]:
    """Restituisce i candidati per una regola di fusione.

    I profili storici V13 usavano il totale famiglie come identificatore
    secondario della componente. Nei censimenti aggiornati quel totale può
    cambiare anche quando la componente geografica è la stessa. Manteniamo
    quindi la corrispondenza esatta come prima scelta e, solo se fallisce,
    rilassiamo il totale conservando obbligatoriamente la zona.
    """

    exact = [
        component
        for component in active
        if component not in selected and selector_match(component, selector)
    ]
    if exact:
        return exact, False

    zone = selector.get("zone")
    total = selector.get("total")
    if zone is None or total is None:
        return [], False

    zone_name = display_text(zone)
    relaxed = [
        component
        for component in active
        if component not in selected and zone_name in component["zones"]
    ]
    return relaxed, bool(relaxed)


def apply_component_merges(active: list[dict[str, Any]], config: Config, settings: Settings, model: WalkingModel, xy: np.ndarray, audit: list[dict[str, Any]]) -> None:
    for rule in config.component_merges:
        selected: list[dict[str, Any]] = []
        for selector in rule.get("components", []):
            matches, relaxed = _component_rule_candidates(active, selected, selector)
            if not matches:
                raise RuntimeError(f"Regola component_merges non risolta: {selector}")
            expected_total = selector.get("total")
            if relaxed and expected_total is not None:
                chosen = min(
                    matches,
                    key=lambda component: (
                        abs(int(component["total"]) - int(expected_total)),
                        component["id"],
                    ),
                )
                message = (
                    f"Regola component_merges adattata per {display_text(selector.get('zone'))}: "
                    f"totale storico {int(expected_total)}, totale corrente {int(chosen['total'])}."
                )
                print(f"AVVISO V13: {message}")
                audit.append({
                    "Azione": "Adattamento regola component_merges",
                    "Dettaglio": message,
                    "Risultato": "Selezionata deterministicamente la componente della stessa zona con totale più vicino.",
                })
            else:
                chosen = min(matches, key=lambda component: component["id"])
            selected.append(chosen)
        if selected:
            merge_components(active, selected, display_text(rule.get("label", " + ".join(sorted(set().union(*(c['zones'] for c in selected)))))), audit)

    # Fallback generale: unisce soltanto coppie entrambe non fattibili che,
    # insieme, diventano fattibili e sono realmente vicine.
    changed = True
    while changed:
        changed = False
        candidates = [c for c in active if not feasible_total(c["total"], settings)]
        best = None
        for i, left in enumerate(candidates):
            for right in candidates[i + 1:]:
                total = left["total"] + right["total"]
                if not feasible_total(total, settings):
                    continue
                distance = min_distance_between(left["members"], right["members"], model, xy)
                if distance > settings.component_merge_max_m:
                    continue
                score = (distance, abs(total - settings.target_families), left["id"], right["id"])
                if best is None or score < best[0]:
                    best = (score, left, right)
        if best is not None:
            _, left, right = best
            merge_components(active, [left, right], f"{left['label']} + {right['label']}", audit)
            changed = True


def donor_preference(component: dict[str, Any], config: Config) -> list[str]:
    for rule in config.borrow_rules:
        selector = rule.get("component", {})
        if selector_match(component, selector):
            return [display_text(zone) for zone in rule.get("donor_zones", [])]
    return []


def borrow_for_infeasible_components(active: list[dict[str, Any]], config: Config, settings: Settings, weights: np.ndarray, xy: np.ndarray, model: WalkingModel, audit: list[dict[str, Any]]) -> None:
    processed: set[int] = set()
    while True:
        targets = [c for c in active if c["members"] and c["total"] >= settings.min_families and not feasible_total(c["total"], settings) and c["id"] not in processed]
        if not targets:
            break
        target = min(targets, key=lambda c: (c["total"], c["id"]))
        processed.add(target["id"])
        preferences = donor_preference(target, config)
        donors = [c for c in active if c is not target and c["members"] and feasible_total(c["total"], settings) and not c["locked"]]
        def donor_rank(donor: dict[str, Any]) -> tuple[Any, ...]:
            rank = min((preferences.index(zone) for zone in donor["zones"] if zone in preferences), default=999)
            return (rank, min_distance_between(target["members"], donor["members"], model, xy), donor["id"])
        donors.sort(key=donor_rank)
        selected = None
        for donor in donors:
            candidates = sorted(
                donor["members"],
                key=lambda row: (min_distance_between({row}, target["members"], model, xy), int(weights[row]), row),
            )
            subsets: list[list[int]] = []
            prefix: list[int] = []
            for row in candidates[:25]:
                prefix = prefix + [row]
                subsets.append(prefix.copy())
            dp: dict[int, tuple[int, ...]] = {0: ()}
            for row in candidates[:20]:
                family = int(weights[row])
                for subtotal, subset in list(dp.items())[::-1]:
                    new_total = subtotal + family
                    if new_total <= 360 and new_total not in dp:
                        dp[new_total] = subset + (row,)
            subsets.extend([list(subset) for subset in dp.values() if subset])
            best_subset = None
            for subset in subsets:
                borrowed = int(weights[subset].sum())
                new_target = target["total"] + borrowed
                donor_remainder = donor["total"] - borrowed
                if not feasible_total(new_target, settings):
                    continue
                if donor_remainder and not feasible_total(donor_remainder, settings):
                    continue
                distances = [min_distance_between({row}, target["members"], model, xy) for row in subset]
                score = (max(distances), sum(distances), len(subset), abs(new_target / candidate_group_counts(new_target, settings)[0] - settings.target_families))
                if best_subset is None or score < best_subset[0]:
                    best_subset = (score, subset, new_target, donor_remainder)
            if best_subset is not None:
                selected = donor, best_subset
                break
        if selected is None:
            raise RuntimeError(f"Impossibile rendere fattibile il blocco {target['label']} ({target['total']} famiglie).")
        donor, (_, subset, new_total, donor_remainder) = selected
        target["members"].update(subset)
        target["zones"].update(donor["zones"])
        target["total"] = new_total
        target["label"] = f"{target['label']} + quota {donor['label']}"
        donor["members"].difference_update(subset)
        donor["total"] = donor_remainder
        audit.append({
            "Azione": "Quota presa da zona vicina",
            "Dettaglio": "; ".join(f"{display_text('')}" + str(int(weights[row])) + " fam. — " + str(row) for row in subset),
            "Risultato": f"{target['label']}: {new_total}; donatore residuo: {donor_remainder}",
        })


def nearest_neighbor_order(ids: Sequence[int], xy: np.ndarray, model: WalkingModel, start_local: int) -> list[int]:
    ids = list(ids)
    matrix = model.distances_m[np.ix_(ids, ids)].astype(float)
    euclidean = pairwise_euclidean(xy[ids])
    matrix = np.where(np.isfinite(matrix), matrix, euclidean * 1.6 + 2000.0)
    remaining = set(range(len(ids)))
    current = int(start_local)
    order: list[int] = []
    while remaining:
        if current not in remaining:
            current = min(remaining)
        order.append(ids[current])
        remaining.remove(current)
        if remaining:
            current = min(remaining, key=lambda j: (matrix[current, j], j))
    return order


def mst_orders(ids: Sequence[int], xy: np.ndarray, model: WalkingModel) -> list[list[int]]:
    ids = list(ids)
    if len(ids) <= 2:
        return [ids, ids[::-1]]
    matrix = model.distances_m[np.ix_(ids, ids)].astype(float)
    euclidean = pairwise_euclidean(xy[ids])
    matrix = np.where(np.isfinite(matrix), matrix, euclidean * 1.6 + 3000.0)
    np.fill_diagonal(matrix, 0.0)
    tree = minimum_spanning_tree(matrix).toarray()
    symmetric = np.minimum(np.where(tree > 0, tree, np.inf), np.where(tree.T > 0, tree.T, np.inf))
    graph = nx.Graph()
    graph.add_nodes_from(range(len(ids)))
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if np.isfinite(symmetric[i, j]):
                graph.add_edge(i, j, weight=float(symmetric[i, j]))
    starts = [
        int(np.argmin(xy[ids, 0])), int(np.argmax(xy[ids, 0])),
        int(np.argmin(xy[ids, 1])), int(np.argmax(xy[ids, 1])),
    ]
    output: list[list[int]] = []
    for start in starts:
        local = list(nx.dfs_preorder_nodes(graph, source=start))
        output.append([ids[i] for i in local])
        output.append([ids[i] for i in reversed(local)])
    return output


def candidate_orders(ids: Iterable[int], df: pd.DataFrame, xy: np.ndarray, model: WalkingModel) -> list[list[int]]:
    ids_array = np.array(sorted(ids), dtype=int)
    local_xy = xy[ids_array]
    orders: list[list[int]] = []
    for angle in np.linspace(0.0, math.pi, 12, endpoint=False):
        projection = local_xy[:, 0] * math.cos(angle) + local_xy[:, 1] * math.sin(angle)
        order = ids_array[np.argsort(projection, kind="stable")].tolist()
        orders.extend([order, order[::-1]])
    center = local_xy.mean(axis=0)
    angle = np.arctan2(local_xy[:, 1] - center[1], local_xy[:, 0] - center[0])
    radius = np.sum((local_xy - center) ** 2, axis=1)
    orders.append(ids_array[np.lexsort((radius, angle))].tolist())
    orders.append(ids_array[np.lexsort((-radius, angle))].tolist())

    temporary = df.loc[ids_array].copy()
    temporary["_civic_number"] = temporary["Civico"].map(civic_number)
    centroids = temporary.groupby("Via")[["_x", "_y"]].mean()
    for direction in np.linspace(0.0, math.pi, 6, endpoint=False):
        street_order = (centroids["_x"] * math.cos(direction) + centroids["_y"] * math.sin(direction)).sort_values().index
        order: list[int] = []
        for street in street_order:
            order.extend(temporary[temporary["Via"].eq(street)].sort_values("_civic_number").index.tolist())
        orders.extend([order, order[::-1]])
    for start in [np.argmin(local_xy[:, 0]), np.argmax(local_xy[:, 0]), np.argmin(local_xy[:, 1]), np.argmax(local_xy[:, 1])]:
        orders.append(nearest_neighbor_order(ids_array, xy, model, int(start)))
    orders.extend(mst_orders(ids_array, xy, model))
    unique: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for order in orders:
        key = tuple(order)
        if len(order) == len(ids_array) and key not in seen:
            seen.add(key)
            unique.append(order)
    return unique


def partition_order_dp(order: list[int], group_count: int, df: pd.DataFrame, weights: np.ndarray, xy: np.ndarray, model: WalkingModel, settings: Settings) -> tuple[list[list[int]], float] | None:
    n = len(order)
    prefix = np.zeros(n + 1, dtype=int)
    prefix[1:] = np.cumsum(weights[order])
    segment_cost: dict[tuple[int, int], float] = {}
    for start in range(n):
        for end in range(start + 1, n + 1):
            total = int(prefix[end] - prefix[start])
            if total > settings.max_families:
                break
            if total < settings.min_families:
                continue
            segment = order[start:end]
            if not group_valid(segment, weights, xy, model, settings):
                continue
            matrix = model.distances_m[np.ix_(segment, segment)]
            segment_cost[start, end] = (
                fast_route_length(segment, model)
                + 0.25 * float(matrix.max())
                + 2.0 * (total - settings.target_families) ** 2
            )
    infinity = 1e30
    dp = np.full((group_count + 1, n + 1), infinity)
    previous = np.full((group_count + 1, n + 1), -1, dtype=int)
    dp[0, 0] = 0.0
    for groups_used in range(1, group_count + 1):
        for end in range(1, n + 1):
            for start in range(groups_used - 1, end):
                cost = segment_cost.get((start, end))
                if cost is None or dp[groups_used - 1, start] >= infinity:
                    continue
                boundary_penalty = 0.0
                if start > 0 and norm(df.loc[order[start - 1], "Via"]) == norm(df.loc[order[start], "Via"]):
                    boundary_penalty = 350.0
                value = dp[groups_used - 1, start] + cost + boundary_penalty
                if value < dp[groups_used, end]:
                    dp[groups_used, end] = value
                    previous[groups_used, end] = start
    if dp[group_count, n] >= infinity:
        return None
    groups: list[list[int]] = []
    end = n
    for groups_used in range(group_count, 0, -1):
        start = int(previous[groups_used, end])
        groups.append(order[start:end])
        end = start
    return list(reversed(groups)), float(dp[group_count, n])


def partition_block_dp(block: dict[str, Any], df: pd.DataFrame, weights: np.ndarray, xy: np.ndarray, model: WalkingModel, settings: Settings) -> list[list[int]] | None:
    orders = candidate_orders(block["members"], df, xy, model)
    for group_count in candidate_group_counts(block["total"], settings):
        best = None
        for order_index, order in enumerate(orders):
            result = partition_order_dp(order, group_count, df, weights, xy, model, settings)
            if result is None:
                continue
            groups, cost = result
            score = (cost, order_index)
            if best is None or score < best[0]:
                best = (score, groups)
        if best is not None:
            return best[1]
    return None


def partition_block_milp(block: dict[str, Any], df: pd.DataFrame, weights: np.ndarray, xy: np.ndarray, model: WalkingModel, settings: Settings) -> list[list[int]] | None:
    ids = np.array(sorted(block["members"]), dtype=int)
    n = len(ids)
    if n == 0:
        return []
    for group_count in candidate_group_counts(block["total"], settings):
        for attempt in range(4):
            kmeans = KMeans(group_count, n_init=10, random_state=settings.seed + attempt)
            kmeans.fit(xy[ids], sample_weight=weights[ids])
            centers = kmeans.cluster_centers_
            cost = np.sqrt(np.sum((xy[ids, None, :] - centers[None, :, :]) ** 2, axis=2))
            variables = n * group_count
            rows = n + 2 * group_count
            constraints = lil_matrix((rows, variables))
            lower: list[float] = []
            upper: list[float] = []
            for i in range(n):
                constraints[i, i * group_count:(i + 1) * group_count] = 1.0
                lower.append(1.0)
                upper.append(1.0)
            for group in range(group_count):
                for i, family in enumerate(weights[ids]):
                    constraints[n + group, i * group_count + group] = int(family)
                lower.append(settings.min_families)
                upper.append(settings.max_families)
            for group in range(group_count):
                for i in range(n):
                    constraints[n + group_count + group, i * group_count + group] = 1.0
                lower.append(1.0)
                upper.append(float(n))
            result = milp(
                c=cost.ravel(),
                integrality=np.ones(variables),
                bounds=Bounds(0.0, 1.0),
                constraints=LinearConstraint(constraints.tocsr(), lower, upper),
                options={"time_limit": 30.0},
            )
            if not result.success:
                continue
            assignment = result.x.reshape(n, group_count).argmax(axis=1)
            groups = [ids[assignment == group].tolist() for group in range(group_count)]
            if all(group_valid(group, weights, xy, model, settings) for group in groups):
                return groups
    return None


def split_failed_block(block: dict[str, Any], df: pd.DataFrame, weights: np.ndarray, xy: np.ndarray, model: WalkingModel, settings: Settings, planning_audit: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ids = np.array(sorted(block["members"]), dtype=int)
    if len(ids) <= 1:
        return [], [block]
    graph = radius_neighbors_graph(xy[ids], settings.fallback_component_radius_m, mode="connectivity", include_self=True)
    labels = connected_components(graph, directed=False)[1]
    if len(set(labels)) <= 1:
        return [], [block]
    feasible_blocks: list[dict[str, Any]] = []
    satellites: list[dict[str, Any]] = []
    for label in sorted(set(labels)):
        members = set(map(int, ids[labels == label]))
        total = int(weights[list(members)].sum())
        item = {
            "id": block["id"] * 100 + int(label),
            "zones": set(block["zones"]),
            "members": members,
            "total": total,
            "locked": block["locked"],
            "label": f"{block['label']} / sottocomponente {label + 1}",
            "origin": "suddivisione di sicurezza",
        }
        if feasible_total(total, settings):
            feasible_blocks.append(item)
        else:
            satellites.append(item)
    planning_audit.append({
        "Azione": "Blocco non percorribile suddiviso",
        "Dettaglio": f"{block['label']} ({block['total']} famiglie)",
        "Risultato": f"{len(feasible_blocks)} blocchi fattibili + {len(satellites)} satelliti",
    })
    return feasible_blocks, satellites


def insert_satellites(
    groups: list[list[int]],
    group_blocks: list[str],
    satellites: list[dict[str, Any]],
    config: Config,
    df: pd.DataFrame,
    weights: np.ndarray,
    xy: np.ndarray,
    model: WalkingModel,
    settings: Settings,
    planning_audit: list[dict[str, Any]],
    warnings: list[str],
) -> None:
    def chunks_for_satellite(satellite: dict[str, Any]) -> list[list[int]]:
        ids = np.array(sorted(satellite["members"]), dtype=int)
        if len(ids) <= 1:
            return [ids.tolist()]
        graph = radius_neighbors_graph(xy[ids], settings.fallback_component_radius_m, mode="connectivity", include_self=True)
        labels = connected_components(graph, directed=False)[1]
        return [np.array(ids)[labels == label].tolist() for label in sorted(set(labels))]

    for satellite in sorted(satellites, key=lambda item: (min(zones_key(z) for z in item["zones"]), item["total"])):
        preferences: list[str] = []
        for zone in satellite["zones"]:
            preferences.extend(config.satellite_donor_preferences.get(zone, []))
        for chunk in chunks_for_satellite(satellite):
            def find_target(part: list[int]) -> tuple[int, float] | None:
                candidates = []
                for group_index, group in enumerate(groups):
                    combined = list(group) + list(part)
                    if not group_valid(combined, weights, xy, model, settings):
                        continue
                    zones = set(df.loc[group, "Zona"])
                    locked_in_group = zones & config.locked_zones
                    if locked_in_group and not set(satellite["zones"]).issubset(locked_in_group):
                        continue
                    preference_rank = min((preferences.index(zone) for zone in zones if zone in preferences), default=999)
                    distance = min_distance_between(part, group, model, xy)
                    total = int(weights[combined].sum())
                    candidates.append(((preference_rank, distance, abs(total - settings.target_families), group_index), group_index, distance))
                if not candidates:
                    return None
                _, index, distance = min(candidates)
                return index, distance

            target = find_target(chunk)
            if target is not None:
                index, distance = target
                groups[index] = list(groups[index]) + chunk
                group_blocks[index] = f"{group_blocks[index]} + satellite {satellite['label']}"
                planning_audit.append({
                    "Azione": "Satellite inserito",
                    "Dettaglio": "; ".join(df.loc[row, "Indirizzo completo"] for row in chunk),
                    "Risultato": f"Territorio provvisorio {index + 1}, distanza {distance:.0f} m, totale {int(weights[groups[index]].sum())}",
                })
                continue
            if len(chunk) > 1:
                for row in chunk:
                    single_target = find_target([row])
                    if single_target is not None:
                        index, distance = single_target
                        groups[index] = list(groups[index]) + [row]
                        group_blocks[index] = f"{group_blocks[index]} + satellite {satellite['label']}"
                        planning_audit.append({
                            "Azione": "Satellite inserito singolarmente",
                            "Dettaglio": df.loc[row, "Indirizzo completo"],
                            "Risultato": f"Territorio provvisorio {index + 1}, distanza {distance:.0f} m, totale {int(weights[groups[index]].sum())}",
                        })
                    else:
                        groups.append([row])
                        group_blocks.append(f"Satellite non assegnabile: {satellite['label']}")
                        warnings.append(f"Satellite non assegnabile senza violare i limiti: {df.loc[row, 'Indirizzo completo']}")
            else:
                groups.append(chunk)
                group_blocks.append(f"Satellite non assegnabile: {satellite['label']}")
                warnings.append(f"Satellite non assegnabile senza violare i limiti: {df.loc[chunk[0], 'Indirizzo completo']}")




def improve_street_cohesion(
    groups: list[list[int]],
    group_blocks: list[str],
    df: pd.DataFrame,
    weights: np.ndarray,
    xy: np.ndarray,
    model: WalkingModel,
    settings: Settings,
    planning_audit: list[dict[str, Any]],
) -> None:
    """Riduce soltanto le spezzature con miglioramento netto globale.

    Uno scambio non viene accettato se ricuce una via ma ne spezza un'altra:
    questa condizione evita oscillazioni e rende la rifinitura deterministica.
    """
    def row_key(row: int) -> tuple[str, str]:
        return norm(df.loc[row, "Zona"]), norm(df.loc[row, "Via"])

    def membership_map() -> dict[tuple[str, str], dict[int, list[int]]]:
        output: dict[tuple[str, str], dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        for group_index, group in enumerate(groups):
            for row in group:
                key = row_key(row)
                if key[1]:
                    output[key][group_index].append(row)
        return output

    def affected_fragment_delta(
        mapping: dict[tuple[str, str], dict[int, list[int]]],
        affected_keys: set[tuple[str, str]],
        primary: int,
        secondary: int,
        new_primary: list[int],
        new_secondary: list[int],
    ) -> int:
        delta = 0
        for key in affected_keys:
            old_groups = set(mapping.get(key, {}))
            new_groups = set(old_groups)
            new_groups.discard(primary)
            new_groups.discard(secondary)
            if any(row_key(row) == key for row in new_primary):
                new_groups.add(primary)
            if any(row_key(row) == key for row in new_secondary):
                new_groups.add(secondary)
            old_fragments = max(0, len(old_groups) - 1)
            new_fragments = max(0, len(new_groups) - 1)
            delta += new_fragments - old_fragments
        return delta

    accepted = 0
    seen_states: set[tuple[tuple[int, ...], ...]] = set()
    for _ in range(40):
        state = tuple(tuple(sorted(group)) for group in groups)
        if state in seen_states:
            break
        seen_states.add(state)
        mapping = membership_map()
        split_keys = sorted(key for key, locations in mapping.items() if len(locations) > 1)
        best = None
        for key in split_keys:
            locations = mapping[key]
            primary = max(locations, key=lambda gi: (len(locations[gi]), int(weights[locations[gi]].sum()), -gi))
            for secondary in sorted(locations):
                if secondary == primary or len(locations[secondary]) != 1:
                    continue
                street_row = locations[secondary][0]
                primary_group = list(groups[primary])
                secondary_group = list(groups[secondary])
                before_route = fast_route_length(primary_group, model) + fast_route_length(secondary_group, model)
                before_balance = abs(int(weights[primary_group].sum()) - settings.target_families) + abs(int(weights[secondary_group].sum()) - settings.target_families)

                options: list[tuple[list[int], list[int], int | None]] = []
                moved_primary = primary_group + [street_row]
                moved_secondary = [row for row in secondary_group if row != street_row]
                if moved_secondary:
                    options.append((moved_primary, moved_secondary, None))
                swap_candidates = [row for row in primary_group if row_key(row) != key]
                swap_candidates.sort(key=lambda row: (min_distance_between({row}, secondary_group, model, xy), abs(int(weights[row]) - int(weights[street_row])), row))
                for swap_row in swap_candidates[:14]:
                    options.append((
                        [row for row in primary_group if row != swap_row] + [street_row],
                        [row for row in secondary_group if row != street_row] + [swap_row],
                        swap_row,
                    ))

                for new_primary, new_secondary, swap_row in options:
                    if not group_valid(new_primary, weights, xy, model, settings):
                        continue
                    if not group_valid(new_secondary, weights, xy, model, settings):
                        continue
                    affected = {key}
                    if swap_row is not None:
                        affected.add(row_key(swap_row))
                    fragment_delta = affected_fragment_delta(mapping, affected, primary, secondary, new_primary, new_secondary)
                    if fragment_delta >= 0:
                        continue
                    after_route = fast_route_length(new_primary, model) + fast_route_length(new_secondary, model)
                    after_balance = abs(int(weights[new_primary].sum()) - settings.target_families) + abs(int(weights[new_secondary].sum()) - settings.target_families)
                    objective = (after_route - before_route) + 18.0 * (after_balance - before_balance) + 450.0 * fragment_delta
                    candidate = (objective, fragment_delta, primary, secondary, new_primary, new_secondary, street_row, swap_row)
                    if best is None or candidate[:2] < best[:2]:
                        best = candidate
        if best is None or best[0] >= 0:
            break
        objective, fragment_delta, primary, secondary, new_primary, new_secondary, street_row, swap_row = best
        groups[primary] = new_primary
        groups[secondary] = new_secondary
        accepted += 1
        planning_audit.append({
            "Azione": "Ricucitura via spezzata",
            "Dettaglio": df.loc[street_row, "Indirizzo completo"] + (f" ↔ {df.loc[swap_row, 'Indirizzo completo']}" if swap_row is not None else ""),
            "Risultato": f"Frammenti {fragment_delta}; territori provvisori {primary + 1}/{secondary + 1}; Δ costo {objective:.1f}",
        })
    if accepted:
        planning_audit.append({
            "Azione": "Rifinitura coesione stradale",
            "Dettaglio": "Solo miglioramenti netti, senza spezzare altre vie",
            "Risultato": f"{accepted} spezzature evitabili ricucite",
        })



@dataclass
class RefinementGraph:
    neighbors: list[list[tuple[int, float]]]
    edges: list[tuple[int, int, float]]
    streets: np.ndarray
    street_orders: dict[str, list[int]]


def build_refinement_graph(df: pd.DataFrame, xy: np.ndarray) -> RefinementGraph:
    """Costruisce il grafo percettivo usato dal critico territoriale.

    Il grafo non sostituisce la rete pedonale: descrive quali civici una persona
    percepisce come vicini sulla mappa. Le vie uguali ricevono più peso, mentre
    i collegamenti oltre 650 m non influenzano il ritocco topologico.
    """
    n = len(df)
    streets = df["Via"].map(norm).to_numpy()
    count = min(12, n)
    distances, indices = NearestNeighbors(n_neighbors=count).fit(xy).kneighbors(xy)
    edge_map: dict[tuple[int, int], float] = {}
    for row in range(n):
        for distance, other in zip(distances[row, 1:], indices[row, 1:]):
            other = int(other)
            distance = float(distance)
            if distance > 650.0:
                continue
            weight = math.exp(-distance / 180.0)
            if streets[row] and streets[row] == streets[other]:
                weight *= 3.5
            if distance < 80.0:
                weight *= 1.6
            key = (row, other) if row < other else (other, row)
            edge_map[key] = max(edge_map.get(key, 0.0), weight)
    neighbors: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    edges: list[tuple[int, int, float]] = []
    for (left, right), weight in sorted(edge_map.items()):
        neighbors[left].append((right, weight))
        neighbors[right].append((left, weight))
        edges.append((left, right, weight))

    street_orders: dict[str, list[int]] = {}
    grouped = df.groupby(df["Via"].map(norm), sort=False).groups
    for street, raw_indices in grouped.items():
        ids = [int(value) for value in raw_indices]
        if not street or len(ids) < 2:
            continue
        points = xy[ids]
        centered = points - points.mean(axis=0)
        try:
            _, _, vectors = np.linalg.svd(centered, full_matrices=False)
            projection = centered @ vectors[0]
            order = np.argsort(projection, kind="stable")
        except np.linalg.LinAlgError:
            order = np.argsort([civic_number(df.loc[index, "Civico"]) for index in ids], kind="stable")
        street_orders[street] = [ids[int(position)] for position in order]
    return RefinementGraph(neighbors, edges, streets, street_orders)


def assignment_from_groups(groups: Sequence[Sequence[int]], size: int) -> np.ndarray:
    assignment = np.full(size, -1, dtype=np.int32)
    for group_index, group in enumerate(groups):
        for row in group:
            if assignment[int(row)] >= 0:
                raise RuntimeError(f"Riga {row} assegnata a più territori prima della rifinitura.")
            assignment[int(row)] = group_index
    if np.any(assignment < 0):
        raise RuntimeError("Almeno un indirizzo non è assegnato prima della rifinitura.")
    return assignment


def groups_from_assignment(assignment: np.ndarray, labels: dict[int, str]) -> tuple[list[list[int]], list[str]]:
    members: dict[int, list[int]] = defaultdict(list)
    for row, group in enumerate(assignment):
        members[int(group)].append(int(row))
    ordered = sorted(members)
    return [members[group] for group in ordered], [labels.get(group, "Rifinitura ricorsiva V13") for group in ordered]


def special_rows(selector: dict[str, Any], df: pd.DataFrame) -> list[int]:
    selected: set[int] = set()
    addresses = {norm(value) for value in selector.get("addresses", [])}
    streets = {norm(value) for value in selector.get("streets", [])}
    zones = {norm(value) for value in selector.get("zones", [])}
    regex_text = display_text(selector.get("address_regex", ""))
    regex = re.compile(regex_text, re.IGNORECASE) if regex_text else None
    for row in range(len(df)):
        address = display_text(df.loc[row, "Indirizzo completo"])
        if addresses and norm(address) in addresses:
            selected.add(row)
            continue
        if streets and norm(df.loc[row, "Via"]) in streets and (not zones or norm(df.loc[row, "Zona"]) in zones):
            selected.add(row)
            continue
        if regex and regex.search(address) and (not zones or norm(df.loc[row, "Zona"]) in zones):
            selected.add(row)
    return sorted(selected)


def apply_forced_address_attachments(
    assignment: np.ndarray,
    labels: dict[int, str],
    special_groups: set[int],
    config: Config,
    df: pd.DataFrame,
    xy: np.ndarray,
    planning_audit: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply municipality-configured attachments after automatic refinement.

    This is intentionally configuration-driven: the generic engine contains no
    configured address. A rule may select one or more addresses and attach them
    to the nearest existing territory, optionally preferring the same street.
    The rule is applied after the adaptive refiner so an automatically-created
    singleton special territory can be removed without being recreated in the
    same run.
    """

    results: list[dict[str, Any]] = []
    for rule_index, rule in enumerate(config.forced_address_attachments, 1):
        strategy = display_text(rule.get("strategy", "nearest_territory"))
        if strategy != "nearest_territory":
            raise RuntimeError(
                f"forced_address_attachments[{rule_index}]: strategia non supportata {strategy!r}"
            )
        rows = special_rows(rule, df)
        if not rows:
            raise RuntimeError(
                f"forced_address_attachments[{rule_index}]: nessun indirizzo selezionato"
            )
        selected = set(rows)
        source_groups = {int(assignment[row]) for row in rows}
        prefer_same_street = bool(rule.get("prefer_same_street", True))
        exclude_special_targets = bool(rule.get("exclude_special_targets", True))
        max_distance_m = float(rule.get("max_distance_m", 3000.0))

        candidates: list[tuple[int, float, int, int]] = []
        for row in rows:
            street = norm(df.loc[row, "Via"])
            for other in range(len(assignment)):
                if other in selected:
                    continue
                group = int(assignment[other])
                if group in source_groups:
                    continue
                if exclude_special_targets and group in special_groups:
                    continue
                distance = float(np.linalg.norm(xy[row] - xy[other]))
                same_street_rank = 0 if prefer_same_street and street and street == norm(df.loc[other, "Via"]) else 1
                candidates.append((same_street_rank, distance, group, other))
        if not candidates:
            raise RuntimeError(
                f"forced_address_attachments[{rule_index}]: nessun territorio destinatario disponibile"
            )
        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        same_street_rank, minimum_distance, target_group, nearest_row = candidates[0]
        if minimum_distance > max_distance_m:
            raise RuntimeError(
                f"forced_address_attachments[{rule_index}]: territorio più vicino a "
                f"{minimum_distance:.1f} m, oltre il limite {max_distance_m:.1f} m"
            )

        for row in rows:
            assignment[row] = target_group

        emptied_groups = {
            group for group in source_groups if not np.any(assignment == group)
        }
        for group in emptied_groups:
            special_groups.discard(group)
            labels.pop(group, None)

        if bool(rule.get("mark_target_special", False)):
            special_groups.add(target_group)
            labels[target_group] = display_text(
                rule.get("label", "Territorio speciale: allegato geografico approvato")
            )

        addresses = [display_text(df.loc[row, "Indirizzo completo"]) for row in rows]
        result = {
            "rule_index": rule_index,
            "addresses": addresses,
            "source_groups": sorted(source_groups),
            "target_group": target_group,
            "target_territory_number_before_compaction": target_group + 1,
            "nearest_address": display_text(df.loc[nearest_row, "Indirizzo completo"]),
            "distance_m": round(minimum_distance, 3),
            "preferred_same_street": same_street_rank == 0,
            "emptied_groups": sorted(emptied_groups),
            "reason": display_text(rule.get("reason", "Allegato al territorio più vicino")),
        }
        results.append(result)
        planning_audit.append({
            "Azione": "Allegato geografico configurato",
            "Dettaglio": "; ".join(addresses),
            "Risultato": (
                f"territorio destinatario {target_group + 1}, vicino {result['nearest_address']}, "
                f"distanza {minimum_distance:.1f} m; {result['reason']}"
            ),
        })
    return results


def extract_special_territories(
    assignment: np.ndarray,
    labels: dict[int, str],
    config: Config,
    df: pd.DataFrame,
    planning_audit: list[dict[str, Any]],
) -> set[int]:
    special_groups: set[int] = set()
    next_group = int(assignment.max()) + 1
    for selector in config.special_territories:
        rows = special_rows(selector, df)
        if not rows:
            continue
        name = display_text(selector.get("name", f"Eccezione geografica {next_group}"))
        assignment[rows] = next_group
        labels[next_group] = f"Territorio speciale: {name}"
        special_groups.add(next_group)
        planning_audit.append({
            "Azione": "Territorio speciale estratto",
            "Dettaglio": name,
            "Risultato": f"{len(rows)} indirizzi, {int(df.loc[rows, 'N. famiglie'].sum())} famiglie",
        })
        next_group += 1
    return special_groups


def refinement_components(ids: Sequence[int], xy: np.ndarray, streets: np.ndarray) -> list[list[int]]:
    ids = [int(value) for value in ids]
    if len(ids) <= 1:
        return [ids]
    local = xy[ids]
    adjacency: list[list[int]] = [[] for _ in ids]
    for left in range(len(ids)):
        for right in range(left + 1, len(ids)):
            distance = float(np.linalg.norm(local[left] - local[right]))
            same_street = bool(streets[ids[left]]) and streets[ids[left]] == streets[ids[right]]
            if distance <= 420.0 or (same_street and distance <= 900.0):
                adjacency[left].append(right)
                adjacency[right].append(left)
    seen: set[int] = set()
    components: list[list[int]] = []
    for start in range(len(ids)):
        if start in seen:
            continue
        seen.add(start)
        stack = [start]
        component: list[int] = []
        while stack:
            position = stack.pop()
            component.append(ids[position])
            for other in adjacency[position]:
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        components.append(component)
    return components


def build_refinement_blocks(
    assignment: np.ndarray,
    df: pd.DataFrame,
    weights: np.ndarray,
    xy: np.ndarray,
    max_block_families: int = 70,
) -> list[list[int]]:
    """Crea micro-blocchi stabili: segmenti vicini della stessa via e territorio."""
    n = len(df)
    parent = list(range(n))
    totals = weights.astype(int).copy()

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left == root_right or assignment[left] != assignment[right]:
            return
        if totals[root_left] + totals[root_right] > max_block_families:
            return
        if root_left > root_right:
            root_left, root_right = root_right, root_left
        parent[root_right] = root_left
        totals[root_left] += totals[root_right]

    grouped = df.groupby(df["Via"].map(norm), sort=False).groups
    for street, raw_indices in grouped.items():
        ids = [int(value) for value in raw_indices]
        if not street or len(ids) < 2:
            continue
        pairs: list[tuple[float, int, int]] = []
        for left in range(len(ids)):
            for right in range(left + 1, len(ids)):
                distance = float(np.linalg.norm(xy[ids[left]] - xy[ids[right]]))
                if distance <= 180.0:
                    pairs.append((distance, ids[left], ids[right]))
        for _, left, right in sorted(pairs):
            union(left, right)

    output: dict[int, list[int]] = defaultdict(list)
    for row in range(n):
        output[find(row)].append(row)
    return list(output.values())


def group_members(assignment: np.ndarray) -> dict[int, list[int]]:
    output: dict[int, list[int]] = defaultdict(list)
    for row, group in enumerate(assignment):
        output[int(group)].append(int(row))
    return output


def refinement_group_valid(
    ids: Sequence[int],
    group: int,
    special_groups: set[int],
    weights: np.ndarray,
    xy: np.ndarray,
    model: WalkingModel,
    relaxed_min: int,
    relaxed_max: int,
) -> bool:
    ids = list(ids)
    if not ids:
        return False
    if group in special_groups:
        return True
    total = int(weights[ids].sum())
    if len(ids) == 1 and total > relaxed_max:
        return True
    if not relaxed_min <= total <= relaxed_max:
        return False
    matrix = model.distances_m[np.ix_(ids, ids)]
    if not np.isfinite(matrix).all() or float(matrix.max()) > 3000.0:
        return False
    if len(ids) > 1:
        delta = xy[ids][:, None, :] - xy[ids][None, :, :]
        if float(np.sqrt(np.sum(delta * delta, axis=2)).max()) > 3000.0:
            return False
    return fast_route_length(ids, model) <= 3300.0


def street_reentries_for(
    assignment: np.ndarray,
    graph: RefinementGraph,
    affected_streets: set[str] | None = None,
) -> tuple[int, int]:
    reentries = 0
    transitions = 0
    for street, ids in graph.street_orders.items():
        if affected_streets is not None and street not in affected_streets:
            continue
        sequence = [int(assignment[row]) for row in ids]
        runs = [sequence[0]]
        for group in sequence[1:]:
            if group != runs[-1]:
                runs.append(group)
        transitions += max(0, len(runs) - 1)
        counts: dict[int, int] = defaultdict(int)
        for group in runs:
            counts[group] += 1
        reentries += sum(value - 1 for value in counts.values() if value > 1)
    return reentries, transitions


def local_refinement_score(
    assignment: np.ndarray,
    affected_groups: set[int],
    affected_rows: set[int],
    affected_streets: set[str],
    graph: RefinementGraph,
    weights: np.ndarray,
    xy: np.ndarray,
    model: WalkingModel,
    special_groups: set[int],
    ideal_min: int,
    ideal_max: int,
    target: int,
) -> tuple[Any, ...]:
    members = group_members(assignment)
    disconnected = 0
    satellite_mass = 0
    route_over = 0.0
    route_sum = 0.0
    hard_capacity = 0
    soft_capacity = 0
    balance_mse = 0
    for group in affected_groups:
        ids = members.get(group, [])
        if not ids:
            disconnected += 100
            satellite_mass += 10000
            continue
        components = refinement_components(ids, xy, graph.streets)
        if len(components) > 1:
            disconnected += len(components) - 1
            components.sort(key=lambda component: int(weights[component].sum()), reverse=True)
            satellite_mass += sum(int(weights[component].sum()) for component in components[1:])
        total = int(weights[ids].sum())
        if group not in special_groups and not (len(ids) == 1 and total > 200):
            if total < 110:
                hard_capacity += 110 - total
            elif total > 200:
                hard_capacity += total - 200
            if total < ideal_min:
                soft_capacity += ideal_min - total
            elif total > ideal_max:
                soft_capacity += total - ideal_max
            balance_mse += (total - target) ** 2
        if group in special_groups:
            continue
        matrix = model.distances_m[np.ix_(ids, ids)]
        walking_diameter = float(matrix.max()) if np.isfinite(matrix).all() else math.inf
        if len(ids) > 1:
            delta = xy[ids][:, None, :] - xy[ids][None, :, :]
            straight_diameter = float(np.sqrt(np.sum(delta * delta, axis=2)).max())
        else:
            straight_diameter = 0.0
        route = fast_route_length(ids, model)
        if not math.isfinite(route):
            route_over += 10000.0
            route_sum += 10000.0
        else:
            route_sum += route
            route_over += max(0.0, route - 3300.0)
            route_over += max(0.0, walking_diameter - 3000.0)
            route_over += max(0.0, straight_diameter - 3000.0)

    island_count = 0
    island_severity = 0.0
    cut_weight = 0.0
    rows_to_check = set(affected_rows)
    for row in list(affected_rows):
        rows_to_check.update(other for other, _ in graph.neighbors[row])
    for row in rows_to_check:
        support: dict[int, float] = defaultdict(float)
        for other, weight in graph.neighbors[row]:
            support[int(assignment[other])] += weight
        if not support:
            continue
        own = support.get(int(assignment[row]), 0.0)
        best_group, best = max(support.items(), key=lambda item: item[1])
        total_support = sum(support.values())
        if best_group != int(assignment[row]) and best > own * 1.5 and best / total_support > 0.52:
            island_count += 1
            island_severity += best - own
    seen_edges: set[tuple[int, int]] = set()
    for left in rows_to_check:
        for right, weight in graph.neighbors[left]:
            key = (left, right) if left < right else (right, left)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            if assignment[left] != assignment[right]:
                cut_weight += weight
    reentries, transitions = street_reentries_for(assignment, graph, affected_streets)
    return (
        disconnected,
        satellite_mass,
        island_count,
        round(island_severity, 5),
        reentries,
        transitions,
        round(cut_weight, 5),
        round(route_over, 3),
        hard_capacity,
        soft_capacity,
        round(route_sum, 3),
        balance_mse,
    )


def global_refinement_residual(
    assignment: np.ndarray,
    graph: RefinementGraph,
    weights: np.ndarray,
    xy: np.ndarray,
    special_groups: set[int],
) -> dict[str, Any]:
    members = group_members(assignment)
    disconnected = 0
    satellite_mass = 0
    for group, ids in members.items():
        components = refinement_components(ids, xy, graph.streets)
        if len(components) > 1:
            disconnected += len(components) - 1
            components.sort(key=lambda component: int(weights[component].sum()), reverse=True)
            satellite_mass += sum(int(weights[component].sum()) for component in components[1:])
    islands = 0
    island_quadratic = 0.0
    cut_weight = 0.0
    for row in range(len(assignment)):
        support: dict[int, float] = defaultdict(float)
        for other, weight in graph.neighbors[row]:
            support[int(assignment[other])] += weight
        if support:
            own = support.get(int(assignment[row]), 0.0)
            best_group, best = max(support.items(), key=lambda item: item[1])
            total_support = sum(support.values())
            if best_group != int(assignment[row]) and best > own * 1.5 and best / total_support > 0.52:
                islands += 1
                island_quadratic += (best - own) ** 2
    for left, right, weight in graph.edges:
        if assignment[left] != assignment[right]:
            cut_weight += weight
    reentries, transitions = street_reentries_for(assignment, graph)
    residual = (
        disconnected * 1_000_000.0
        + satellite_mass * 10_000.0
        + islands * 1_000.0
        + island_quadratic * 50.0
        + reentries * 500.0
        + cut_weight
    )
    return {
        "componenti_disconnesse": disconnected,
        "famiglie_satelliti": satellite_mass,
        "isole": islands,
        "rientri_vie": reentries,
        "transizioni_vie": transitions,
        "taglio_vicini": round(cut_weight, 3),
        "residuo_quadratico": round(residual, 3),
    }


def candidate_moves(
    assignment: np.ndarray,
    blocks: list[list[int]],
    graph: RefinementGraph,
    special_groups: set[int],
) -> list[tuple[float, float, list[int], int, int]]:
    members = group_members(assignment)
    candidates: list[tuple[float, float, list[int], int, int]] = []
    for block in blocks:
        source = int(assignment[block[0]])
        if source in special_groups or any(int(assignment[row]) != source for row in block):
            continue
        if len(members[source]) == len(block):
            continue
        support: dict[int, float] = defaultdict(float)
        block_set = set(block)
        for row in block:
            for other, weight in graph.neighbors[row]:
                if other not in block_set:
                    support[int(assignment[other])] += weight
        own = support.get(source, 0.0)
        for target, value in sorted(support.items(), key=lambda item: item[1], reverse=True)[:4]:
            if target == source or target in special_groups:
                continue
            ratio = (value + 1e-9) / (own + 1e-9)
            if ratio < 0.82 and value < 1.4:
                continue
            candidates.append((value - own, ratio, block, source, target))
    # Prima i blocchi chiaramente circondati da un altro territorio (rapporto),
    # poi il guadagno assoluto. Il cap evita che supporto proprio quasi zero
    # domini in modo numericamente instabile.
    candidates.sort(key=lambda item: (-min(item[1], 50.0), -item[0], min(item[2]), item[3], item[4]))
    return candidates


def try_best_move(
    assignment: np.ndarray,
    blocks: list[list[int]],
    graph: RefinementGraph,
    df: pd.DataFrame,
    weights: np.ndarray,
    xy: np.ndarray,
    model: WalkingModel,
    special_groups: set[int],
    ideal_min: int,
    ideal_max: int,
    target_families: int,
    candidate_limit: int,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    members = group_members(assignment)
    best: tuple[tuple[Any, ...], np.ndarray, dict[str, Any]] | None = None
    for _, _, block, source, target in candidate_moves(assignment, blocks, graph, special_groups)[:candidate_limit]:
        block_set = set(block)
        source_new = [row for row in members[source] if row not in block_set]
        target_new = members[target] + block
        if not refinement_group_valid(source_new, source, special_groups, weights, xy, model, 110, 200):
            continue
        if not refinement_group_valid(target_new, target, special_groups, weights, xy, model, 110, 200):
            continue
        affected_groups = {source, target}
        affected_rows = set(members[source]) | set(members[target])
        affected_streets = {graph.streets[row] for row in affected_rows if graph.streets[row]}
        before = local_refinement_score(
            assignment, affected_groups, affected_rows, affected_streets, graph,
            weights, xy, model, special_groups, ideal_min, ideal_max, target_families,
        )
        trial = assignment.copy()
        trial[block] = target
        after = local_refinement_score(
            trial, affected_groups, affected_rows, affected_streets, graph,
            weights, xy, model, special_groups, ideal_min, ideal_max, target_families,
        )
        if after >= before:
            continue
        detail = {
            "Azione": "Spostamento topologico",
            "Dettaglio": "; ".join(display_text(df.loc[row, "Indirizzo completo"]) for row in block),
            "Risultato": (
                f"territorio {source + 1} → {target + 1}; "
                f"{int(weights[block].sum())} famiglie; score {before[:7]} → {after[:7]}"
            ),
            "source": source,
            "target": target,
            "rows": list(block),
        }
        candidate = (after, trial, detail)
        if best is None or candidate[0] < best[0]:
            best = candidate
    if best is None:
        return assignment, None
    return best[1], best[2]


def try_best_swap(
    assignment: np.ndarray,
    blocks: list[list[int]],
    graph: RefinementGraph,
    df: pd.DataFrame,
    weights: np.ndarray,
    xy: np.ndarray,
    model: WalkingModel,
    special_groups: set[int],
    ideal_min: int,
    ideal_max: int,
    target_families: int,
    candidate_limit: int,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    move_candidates = candidate_moves(assignment, blocks, graph, special_groups)[:candidate_limit]
    members = group_members(assignment)
    best: tuple[tuple[Any, ...], np.ndarray, dict[str, Any]] | None = None
    by_pair: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    for _, _, block, source, target in move_candidates:
        by_pair[(source, target)].append(block)
    pairs = sorted({tuple(sorted(pair)) for pair in by_pair})
    for left_group, right_group in pairs:
        left_blocks = by_pair.get((left_group, right_group), [])[:8]
        right_blocks = by_pair.get((right_group, left_group), [])[:8]
        if not left_blocks or not right_blocks:
            continue
        for left_block in left_blocks:
            for right_block in right_blocks:
                left_set = set(left_block)
                right_set = set(right_block)
                new_left = [row for row in members[left_group] if row not in left_set] + right_block
                new_right = [row for row in members[right_group] if row not in right_set] + left_block
                if not refinement_group_valid(new_left, left_group, special_groups, weights, xy, model, 110, 200):
                    continue
                if not refinement_group_valid(new_right, right_group, special_groups, weights, xy, model, 110, 200):
                    continue
                affected_groups = {left_group, right_group}
                affected_rows = set(members[left_group]) | set(members[right_group])
                affected_streets = {graph.streets[row] for row in affected_rows if graph.streets[row]}
                before = local_refinement_score(
                    assignment, affected_groups, affected_rows, affected_streets, graph,
                    weights, xy, model, special_groups, ideal_min, ideal_max, target_families,
                )
                trial = assignment.copy()
                trial[left_block] = right_group
                trial[right_block] = left_group
                after = local_refinement_score(
                    trial, affected_groups, affected_rows, affected_streets, graph,
                    weights, xy, model, special_groups, ideal_min, ideal_max, target_families,
                )
                if after >= before:
                    continue
                detail = {
                    "Azione": "Scambio topologico",
                    "Dettaglio": (
                        "; ".join(display_text(df.loc[row, "Indirizzo completo"]) for row in left_block)
                        + " ↔ "
                        + "; ".join(display_text(df.loc[row, "Indirizzo completo"]) for row in right_block)
                    ),
                    "Risultato": f"territori {left_group + 1}/{right_group + 1}; score {before[:7]} → {after[:7]}",
                    "source": left_group,
                    "target": right_group,
                    "rows": list(left_block) + list(right_block),
                }
                candidate = (after, trial, detail)
                if best is None or candidate[0] < best[0]:
                    best = candidate
    if best is None:
        return assignment, None
    return best[1], best[2]




def outside_ideal_penalty(total: int, lower: int = 120, upper: int = 180) -> int:
    if total < lower:
        return (lower - total) ** 2
    if total > upper:
        return (total - upper) ** 2
    return 0


def restore_capacity_without_topology_regression(
    assignment: np.ndarray,
    graph: RefinementGraph,
    df: pd.DataFrame,
    weights: np.ndarray,
    xy: np.ndarray,
    model: WalkingModel,
    special_groups: set[int],
    target_families: int,
    max_moves: int = 40,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Riporta i totali verso 120-180 senza riaprire isole o intrecci.

    Il bilanciamento viene eseguito solo dopo la rifinitura topologica e non può
    peggiorare i primi otto criteri del critico (inclusi i limiti pedonali).
    """
    audit: list[dict[str, Any]] = []
    for _ in range(max_moves):
        members = group_members(assignment)
        totals = {group: int(weights[ids].sum()) for group, ids in members.items()}
        blocks = build_refinement_blocks(assignment, df, weights, xy)
        best: tuple[int, tuple[Any, ...], np.ndarray, dict[str, Any]] | None = None
        for block in blocks:
            source = int(assignment[block[0]])
            if source in special_groups or any(int(assignment[row]) != source for row in block):
                continue
            if len(members[source]) == len(block):
                continue
            block_total = int(weights[block].sum())
            support: dict[int, float] = defaultdict(float)
            block_set = set(block)
            for row in block:
                for other, weight in graph.neighbors[row]:
                    if other not in block_set:
                        support[int(assignment[other])] += weight
            for target, _ in sorted(support.items(), key=lambda item: item[1], reverse=True)[:4]:
                if target == source or target in special_groups:
                    continue
                before_balance = outside_ideal_penalty(totals[source]) + outside_ideal_penalty(totals[target])
                after_source_total = totals[source] - block_total
                after_target_total = totals[target] + block_total
                after_balance = outside_ideal_penalty(after_source_total) + outside_ideal_penalty(after_target_total)
                if after_balance >= before_balance:
                    continue
                source_new = [row for row in members[source] if row not in block_set]
                target_new = members[target] + block
                if not refinement_group_valid(source_new, source, special_groups, weights, xy, model, 110, 200):
                    continue
                if not refinement_group_valid(target_new, target, special_groups, weights, xy, model, 110, 200):
                    continue
                affected_groups = {source, target}
                affected_rows = set(members[source]) | set(members[target])
                affected_streets = {graph.streets[row] for row in affected_rows if graph.streets[row]}
                before = local_refinement_score(
                    assignment, affected_groups, affected_rows, affected_streets, graph,
                    weights, xy, model, special_groups, 120, 180, target_families,
                )
                trial = assignment.copy()
                trial[block] = target
                after = local_refinement_score(
                    trial, affected_groups, affected_rows, affected_streets, graph,
                    weights, xy, model, special_groups, 120, 180, target_families,
                )
                # Nessun peggioramento dei criteri logici/topologici/pedonali.
                if after[:8] > before[:8]:
                    continue
                gain = before_balance - after_balance
                detail = {
                    "Azione": "Ribilanciamento subordinato",
                    "Dettaglio": "; ".join(display_text(df.loc[row, "Indirizzo completo"]) for row in block),
                    "Risultato": (
                        f"territorio {source + 1} → {target + 1}; "
                        f"totali {totals[source]}/{totals[target]} → {after_source_total}/{after_target_total}; "
                        f"penalità {before_balance} → {after_balance}"
                    ),
                }
                candidate = (gain, after, trial, detail)
                if best is None or candidate[0] > best[0] or (candidate[0] == best[0] and candidate[1] < best[1]):
                    best = candidate
        if best is None:
            break
        assignment = best[2]
        audit.append(best[3])
    return assignment, audit

def recursive_territorial_refinement(
    groups: list[list[int]],
    group_blocks: list[str],
    config: Config,
    df: pd.DataFrame,
    weights: np.ndarray,
    xy: np.ndarray,
    model: WalkingModel,
    settings: Settings,
    planning_audit: list[dict[str, Any]],
    warnings: list[str],
    max_layers: int = 4,
    moves_per_layer: int = 15,
    epsilon: float = 0.00001,
) -> tuple[list[list[int]], list[str], dict[str, Any]]:
    """Rifinitore gerarchico: osserva il residuo e modifica solo i confini peggiori."""
    assignment = assignment_from_groups(groups, len(df))
    labels = {index: label for index, label in enumerate(group_blocks)}
    special_groups = extract_special_territories(assignment, labels, config, df, planning_audit)
    graph = build_refinement_graph(df, xy)
    before_report = global_refinement_residual(assignment, graph, weights, xy, special_groups)
    previous_residual = float(before_report["residuo_quadratico"])
    accepted = 0
    layer_reports: list[dict[str, Any]] = []

    for layer in range(1, max_layers + 1):
        layer_moves = 0
        blocks = build_refinement_blocks(assignment, df, weights, xy)
        for _ in range(moves_per_layer):
            updated, detail = try_best_move(
                assignment, blocks, graph, df, weights, xy, model, special_groups,
                120, 180, settings.target_families, candidate_limit=120,
            )
            if detail is None:
                updated, detail = try_best_swap(
                    assignment, blocks, graph, df, weights, xy, model, special_groups,
                    120, 180, settings.target_families, candidate_limit=60,
                )
            if detail is None:
                break
            assignment = updated
            planning_audit.append({key: value for key, value in detail.items() if key in {"Azione", "Dettaglio", "Risultato"}})
            accepted += 1
            layer_moves += 1

        report = global_refinement_residual(assignment, graph, weights, xy, special_groups)
        residual = float(report["residuo_quadratico"])
        print(f"  Rifinitura V13 layer {layer}: {layer_moves} mosse, residuo {previous_residual:.1f} -> {residual:.1f}", flush=True)
        relative = (previous_residual - residual) / max(previous_residual, 1.0)
        report.update({"layer": layer, "mosse": layer_moves, "miglioramento_relativo": round(relative, 6)})
        layer_reports.append(report)
        planning_audit.append({
            "Azione": f"Layer ricorsivo {layer}",
            "Dettaglio": f"{layer_moves} modifiche accettate",
            "Risultato": (
                f"residuo {previous_residual:.1f} → {residual:.1f}; "
                f"isole={report['isole']}; rientri={report['rientri_vie']}; "
                f"componenti={report['componenti_disconnesse']}"
            ),
        })
        if layer_moves == 0 or relative < epsilon:
            break
        previous_residual = residual

    assignment, balance_audit = restore_capacity_without_topology_regression(
        assignment, graph, df, weights, xy, model, special_groups, settings.target_families,
    )
    planning_audit.extend(balance_audit)
    if balance_audit:
        planning_audit.append({
            "Azione": "Ribilanciamento finale V13",
            "Dettaglio": "Solo mosse senza regressione topologica",
            "Risultato": f"{len(balance_audit)} spostamenti",
        })

    # Passo D: il generatore legacy consegna l'assegnazione a un rifinitore
    # modulare. Generatore, critico e verificatore restano separati; una
    # proposta non viene applicata finché non migliora il vettore
    # lessicografico e non supera i controlli rigidi/pedonali.
    adaptive_summary: dict[str, Any] | None = None
    project_src = SCRIPT_DIR.parent / "src"
    if project_src.is_dir() and str(project_src) not in sys.path:
        sys.path.insert(0, str(project_src))
    try:
        from generatore_territori.refinement import RefinerConfig, refine_assignment
        from generatore_territori.topology import build_topology_graph
    except ImportError:
        warnings.append(
            "Rifinitore adattivo Passo D non disponibile; conservata la sola rifinitura legacy."
        )
    else:
        topology_graph = build_topology_graph(xy, df["Via"], df["Civico"])

        def adaptive_group_validator(
            rows: Sequence[int],
            group: int,
            special: bool,
        ) -> tuple[bool, str]:
            if special:
                return True, ""
            valid = refinement_group_valid(
                rows,
                group,
                set(),
                weights,
                xy,
                model,
                110,
                200,
            )
            return valid, f"territorio {group + 1} non supera i limiti pedonali legacy"

        adaptive = refine_assignment(
            assignment,
            topology_graph,
            weights=weights,
            walking_distances_m=model.distances_m,
            special_groups=special_groups,
            special_labels={
                group: labels[group]
                for group in special_groups
                if group in labels
            },
            config=RefinerConfig(
                target_families=settings.target_families,
                # Budget deterministico: il precedente cutoff a 120 secondi
                # lasciava completare 6 o 7 cicli secondo il carico della
                # macchina, producendo assegnazioni diverse a parita di input.
                maximum_iterations=6,
                time_limit_s=None,
            ),
            group_validator=adaptive_group_validator,
        )
        assignment = adaptive.assignment
        special_groups = set(adaptive.special_groups)
        labels.update(adaptive.special_labels)
        adaptive_summary = adaptive.summary()
        accepted += adaptive.accepted
        for entry in adaptive.audit:
            if entry.outcome != "accepted":
                continue
            addresses = "; ".join(
                display_text(df.loc[row, "Indirizzo completo"])
                for row in entry.moved_rows
            )
            planning_audit.append({
                "Azione": f"Passo D · {entry.kind}",
                "Dettaglio": addresses,
                "Risultato": (
                    f"{entry.reason}; vettore {entry.before_vector.as_tuple()}"
                    f" → {entry.after_vector.as_tuple() if entry.after_vector is not None else 'n/d'}"
                ),
            })
        planning_audit.append({
            "Azione": "Rifinitore adattivo Passo D",
            "Dettaglio": (
                f"{adaptive.accepted} accettate, {adaptive.rejected} rifiutate, "
                f"{adaptive.cycle_rejections} cicliche"
            ),
            "Risultato": (
                f"{adaptive.initial_report.error_vector.as_tuple()} → "
                f"{adaptive.final_report.error_vector.as_tuple()}; "
                f"arresto={adaptive.stop_reason}"
            ),
        })

    forced_attachments = apply_forced_address_attachments(
        assignment, labels, special_groups, config, df, xy, planning_audit
    )
    final_groups, final_blocks = groups_from_assignment(assignment, labels)
    after_report = global_refinement_residual(assignment, graph, weights, xy, special_groups)
    if accepted == 0:
        warnings.append("Il rifinitore V13 non ha trovato modifiche topologiche verificabili.")
    summary = {
        "prima": before_report,
        "dopo": after_report,
        "mosse_accettate": accepted,
        "layers": layer_reports,
        "special_groups": sorted(special_groups),
        "forced_attachments": forced_attachments,
        "adattiva": adaptive_summary,
    }
    return final_groups, final_blocks, summary


def plan_and_partition(df: pd.DataFrame, config: Config, settings: Settings, model: WalkingModel) -> tuple[list[list[int]], list[str], list[dict[str, Any]], list[str]]:
    weights = df["N. famiglie"].to_numpy(int)
    xy = df[["_x", "_y"]].to_numpy(float)
    planning_audit: list[dict[str, Any]] = []
    warnings: list[str] = []
    oversize = [[int(index)] for index in np.flatnonzero(weights > settings.max_families)]
    components = make_zone_components(df, weights, xy, settings, config.locked_zones)
    apply_component_merges(components, config, settings, model, xy, planning_audit)
    satellites = [component for component in components if component["total"] < settings.min_families]
    active = [component for component in components if component not in satellites]
    borrow_for_infeasible_components(active, config, settings, weights, xy, model, planning_audit)
    active = [component for component in active if component["members"]]
    groups: list[list[int]] = []
    group_blocks: list[str] = []
    pending = sorted(active, key=lambda block: (min(zones_key(zone) for zone in block["zones"]), block["total"]))
    while pending:
        block = pending.pop(0)
        print(f"Partizione blocco {block['label']}: {block['total']} famiglie, {len(block['members'])} indirizzi")
        if len(block["members"]) > 40:
            partition = partition_block_milp(block, df, weights, xy, model, settings)
            method = "MILP capacitated"
            if partition is None:
                partition = partition_block_dp(block, df, weights, xy, model, settings)
                method = "DP spaziale fallback"
        else:
            partition = partition_block_dp(block, df, weights, xy, model, settings)
            method = "DP spaziale multi-ordine"
            if partition is None:
                partition = partition_block_milp(block, df, weights, xy, model, settings)
                method = "MILP capacitated fallback"
        if partition is None:
            split_blocks, split_satellites = split_failed_block(block, df, weights, xy, model, settings, planning_audit)
            if split_blocks:
                pending = split_blocks + pending
                satellites.extend(split_satellites)
                continue
            raise RuntimeError(
                f"Il blocco {block['label']} ({block['total']} famiglie) non può essere partizionato "
                "rispettando contemporaneamente capacità e limiti pedonali."
            )
        for group in partition:
            groups.append(group)
            group_blocks.append(block["label"])
        planning_audit.append({
            "Azione": "Blocco partizionato",
            "Dettaglio": f"{block['label']}: {block['total']} famiglie / {len(block['members'])} indirizzi",
            "Risultato": f"{len(partition)} territori con {method}: " + ", ".join(str(int(weights[group].sum())) for group in partition),
        })

    insert_satellites(groups, group_blocks, satellites, config, df, weights, xy, model, settings, planning_audit, warnings)
    improve_street_cohesion(groups, group_blocks, df, weights, xy, model, settings, planning_audit)
    for group in oversize:
        groups.append(group)
        group_blocks.append("Civico indivisibile oltre il massimo")
        warnings.append(
            f"Civico indivisibile sopra {settings.max_families}: {df.loc[group[0], 'Indirizzo completo']} "
            f"({int(weights[group].sum())} famiglie)."
        )

    groups, group_blocks, refinement_summary = recursive_territorial_refinement(
        groups, group_blocks, config, df, weights, xy, model, settings,
        planning_audit, warnings,
    )
    planning_audit.append({
        "Azione": "Riepilogo rifinitura V13",
        "Dettaglio": f"{refinement_summary['mosse_accettate']} mosse accettate",
        "Risultato": (
            f"residuo {refinement_summary['prima']['residuo_quadratico']} → "
            f"{refinement_summary['dopo']['residuo_quadratico']}"
        ),
    })

    # Ordinamento stabile: zona, poi nord->sud e ovest->est.
    order = sorted(
        range(len(groups)),
        key=lambda index: (
            min((zones_key(zone) for zone in set(df.loc[groups[index], "Zona"])), default=(9999, "")),
            -float(df.loc[groups[index], "lat"].mean()),
            float(df.loc[groups[index], "lon"].mean()),
            index,
        ),
    )
    groups = [groups[index] for index in order]
    group_blocks = [group_blocks[index] for index in order]
    return groups, group_blocks, planning_audit, warnings


def quality_label(metrics: dict[str, Any], settings: Settings) -> str:
    if metrics["route_m"] <= 1200 and metrics["walking_diameter_m"] <= 900:
        return "Compatto"
    if metrics["route_m"] <= 2000 and metrics["walking_diameter_m"] <= 1600:
        return "Comodo"
    if metrics["route_m"] <= settings.max_route_m and metrics["walking_diameter_m"] <= settings.max_walking_diameter_m:
        return "Normale"
    return "Da ricontrollare"


def prepare_territory_rows(group: list[int], df: pd.DataFrame, model: WalkingModel) -> pd.DataFrame:
    order, _ = route_order(group, model)
    data = df.loc[order].copy()
    data.insert(0, "Ordine", np.arange(1, len(data) + 1))
    columns = ["Ordine", "Zona", "Via", "Civico", "Indirizzo completo", "Unità territoriale", "Indirizzo geocodifica", "N. famiglie", "Portiere", "Note", "lat", "lon", "Geocodifica"]
    return data[[column for column in columns if column in data.columns]]


def export_excel(result: GenerationResult, output_path: Path, settings: Settings) -> pd.DataFrame:
    df = result.data
    weights = df["N. famiglie"].to_numpy(int)
    xy = df[["_x", "_y"]].to_numpy(float)
    summary_rows: list[dict[str, Any]] = []
    prepared: list[pd.DataFrame] = []
    for number, (group, block) in enumerate(zip(result.groups, result.group_blocks), start=1):
        metrics = group_metrics(group, weights, xy, result.model)
        territory = prepare_territory_rows(group, df, result.model)
        prepared.append(territory)
        porter_count = int(territory["Portiere"].map(yes_porter).sum())
        status = "OK"
        if block.startswith("Territorio speciale:"):
            status = "SPECIALE GEOGRAFICO"
        elif len(group) == 1 and metrics["total"] > 200:
            status = "INDIVISIBILE > MAX"
        elif settings.min_families <= metrics["total"] <= settings.max_families:
            status = "OK"
        elif 110 <= metrics["total"] <= 200:
            status = "ACCETTABILE V13"
        else:
            status = "FUORI SOGLIA"
        summary_rows.append({
            "Territorio": number,
            "Famiglie": metrics["total"],
            "Civici": len(group),
            "Zone": " | ".join(sorted(set(df.loc[group, "Zona"]), key=zones_key)),
            "Blocco di pianificazione": block,
            "Percorso esterno km": round(metrics["route_m"] / 1000.0, 3) if math.isfinite(metrics["route_m"]) else None,
            "Diametro pedonale km": round(metrics["walking_diameter_m"] / 1000.0, 3) if math.isfinite(metrics["walking_diameter_m"]) else None,
            "Diametro geometrico km": round(metrics["straight_diameter_m"] / 1000.0, 3),
            "Civici con portiere": porter_count,
            "Giorno consigliato": "Feriale consigliato" if porter_count else "Nessun vincolo da portiere",
            "Qualità": quality_label(metrics, settings),
            "Stato": status,
        })
    summary = pd.DataFrame(summary_rows)
    corrections_frame = pd.DataFrame(result.corrections)
    if corrections_frame.empty:
        # Un foglio completamente vuoto sembra un export rotto. Conserviamo
        # l'audit esplicito senza fingere che sia stata applicata una modifica.
        corrections_frame = pd.DataFrame(
            [
                {
                    "Esito": "Nessuna correzione applicata",
                    "Dettaglio": "0 correzioni manuali necessarie per questo input",
                }
            ]
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        summary.to_excel(writer, sheet_name="Riepilogo", index=False)
        corrections_frame.to_excel(writer, sheet_name="Correzioni input", index=False)
        pd.DataFrame(result.duplicate_audit).to_excel(writer, sheet_name="Audit duplicati", index=False)
        pd.DataFrame(result.geocode_audit).to_excel(writer, sheet_name="Audit geocodifica", index=False)
        pd.DataFrame(result.planning_audit).to_excel(writer, sheet_name="Audit pianificazione", index=False)
        for number, territory in enumerate(prepared, start=1):
            territory.to_excel(writer, sheet_name=f"Territorio {number:03d}", index=False)
        workbook = writer.book
        # XlsxWriter usa l'ora corrente nelle proprietà core. Un valore fisso
        # rende il workbook ripetibile byte per byte a parità di contenuto;
        # i tempi reali restano nel log esterno, non nell'audit Excel.
        workbook.set_properties({
            "title": "Generatore Di Territori",
            "subject": "Territori pedonali e audit",
            "author": "Generatore Di Territori",
            "created": datetime(2000, 1, 1),
        })
        header = workbook.add_format({"bold": True, "font_color": "white", "bg_color": "#1F4E78", "border": 1, "align": "center", "valign": "vcenter"})
        good = workbook.add_format({"bg_color": "#E2F0D9", "font_color": "#375623"})
        warn = workbook.add_format({"bg_color": "#FFF2CC", "font_color": "#7F6000"})
        bad = workbook.add_format({"bg_color": "#F4CCCC", "font_color": "#9C0006"})
        for sheet_name, worksheet in writer.sheets.items():
            if sheet_name == "Riepilogo":
                frame = summary
            elif sheet_name == "Correzioni input":
                frame = corrections_frame
            elif sheet_name == "Audit duplicati":
                frame = pd.DataFrame(result.duplicate_audit)
            elif sheet_name == "Audit geocodifica":
                frame = pd.DataFrame(result.geocode_audit)
            elif sheet_name == "Audit pianificazione":
                frame = pd.DataFrame(result.planning_audit)
            else:
                frame = prepared[int(sheet_name.split()[-1]) - 1]
            for column_index, column in enumerate(frame.columns):
                worksheet.write(0, column_index, column, header)
                max_len = max([len(str(column))] + [len(str(v)) for v in frame[column].head(500).fillna("")])
                worksheet.set_column(column_index, column_index, min(42, max(10, max_len + 2)))
            worksheet.freeze_panes(1, 0)
            if len(frame) and len(frame.columns):
                worksheet.autofilter(0, 0, len(frame), len(frame.columns) - 1)
        if len(summary):
            ws = writer.sheets["Riepilogo"]
            status_col = summary.columns.get_loc("Stato")
            quality_col = summary.columns.get_loc("Qualità")
            ws.conditional_format(1, status_col, len(summary), status_col, {"type": "text", "criteria": "containing", "value": "OK", "format": good})
            ws.conditional_format(1, status_col, len(summary), status_col, {"type": "text", "criteria": "containing", "value": "INDIVISIBILE", "format": warn})
            ws.conditional_format(1, status_col, len(summary), status_col, {"type": "text", "criteria": "containing", "value": "FUORI", "format": bad})
            ws.conditional_format(1, quality_col, len(summary), quality_col, {"type": "text", "criteria": "containing", "value": "Compatto", "format": good})
    return summary


def voronoi_finite_regions(points: np.ndarray, radius: float) -> tuple[list[list[int]], np.ndarray]:
    """Converte le regioni infinite di scipy.Voronoi in poligoni finiti."""
    diagram = Voronoi(points)
    new_regions: list[list[int]] = []
    new_vertices = diagram.vertices.tolist()
    center = points.mean(axis=0)
    all_ridges: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for (left, right), (v1, v2) in zip(diagram.ridge_points, diagram.ridge_vertices):
        all_ridges[int(left)].append((int(right), int(v1), int(v2)))
        all_ridges[int(right)].append((int(left), int(v1), int(v2)))
    for point_index, region_index in enumerate(diagram.point_region):
        vertices = diagram.regions[region_index]
        if vertices and all(vertex >= 0 for vertex in vertices):
            new_regions.append([int(vertex) for vertex in vertices])
            continue
        region = [int(vertex) for vertex in vertices if vertex >= 0]
        for other, v1, v2 in all_ridges[point_index]:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0:
                continue
            tangent = points[other] - points[point_index]
            length = float(np.linalg.norm(tangent))
            if length <= 1e-9:
                continue
            tangent /= length
            normal = np.array([-tangent[1], tangent[0]])
            midpoint = points[[point_index, other]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, normal)) * normal
            far_point = diagram.vertices[v2] + direction * radius
            region.append(len(new_vertices))
            new_vertices.append(far_point.tolist())
        polygon = np.asarray([new_vertices[vertex] for vertex in region])
        centroid = polygon.mean(axis=0)
        angles = np.arctan2(polygon[:, 1] - centroid[1], polygon[:, 0] - centroid[0])
        new_regions.append([region[index] for index in np.argsort(angles)])
    return new_regions, np.asarray(new_vertices, dtype=float)


def clip_polygon_rectangle(
    polygon: list[tuple[float, float]],
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
) -> list[tuple[float, float]]:
    def clip(
        points: list[tuple[float, float]],
        inside: Any,
        intersect: Any,
    ) -> list[tuple[float, float]]:
        if not points:
            return []
        output: list[tuple[float, float]] = []
        previous = points[-1]
        previous_inside = inside(previous)
        for current in points:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    output.append(intersect(previous, current))
                output.append(current)
            elif previous_inside:
                output.append(intersect(previous, current))
            previous = current
            previous_inside = current_inside
        return output

    def vertical(a: tuple[float, float], b: tuple[float, float], x: float) -> tuple[float, float]:
        if abs(b[0] - a[0]) < 1e-12:
            return (x, a[1])
        ratio = (x - a[0]) / (b[0] - a[0])
        return (x, a[1] + ratio * (b[1] - a[1]))

    def horizontal(a: tuple[float, float], b: tuple[float, float], y: float) -> tuple[float, float]:
        if abs(b[1] - a[1]) < 1e-12:
            return (a[0], y)
        ratio = (y - a[1]) / (b[1] - a[1])
        return (a[0] + ratio * (b[0] - a[0]), y)

    result = polygon
    result = clip(result, lambda point: point[0] >= min_x, lambda a, b: vertical(a, b, min_x))
    result = clip(result, lambda point: point[0] <= max_x, lambda a, b: vertical(a, b, max_x))
    result = clip(result, lambda point: point[1] >= min_y, lambda a, b: horizontal(a, b, min_y))
    result = clip(result, lambda point: point[1] <= max_y, lambda a, b: horizontal(a, b, max_y))
    return result


def territory_voronoi_cells(
    df: pd.DataFrame,
    groups: Sequence[Sequence[int]],
    colors: Sequence[str],
) -> list[dict[str, Any]]:
    xy = df[["_x", "_y"]].to_numpy(float).copy()
    if len(xy) < 4:
        return []
    # Voronoi non accetta coordinate duplicate: jitter inferiore a un metro,
    # deterministico e solo grafico. Le coordinate reali restano invariate.
    duplicates: dict[tuple[int, int], int] = defaultdict(int)
    for row in range(len(xy)):
        key = (int(round(xy[row, 0] * 10)), int(round(xy[row, 1] * 10)))
        occurrence = duplicates[key]
        duplicates[key] += 1
        if occurrence:
            angle = (row * 2.399963229728653) % (2.0 * math.pi)
            radius = 0.7 + 0.45 * occurrence
            xy[row, 0] += math.cos(angle) * radius
            xy[row, 1] += math.sin(angle) * radius
    span = max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])), 1000.0)
    regions, vertices = voronoi_finite_regions(xy, radius=span * 2.5)
    margin = 180.0
    min_x, max_x = float(xy[:, 0].min() - margin), float(xy[:, 0].max() + margin)
    min_y, max_y = float(xy[:, 1].min() - margin), float(xy[:, 1].max() + margin)
    reference = math.radians(float(df["lat"].mean()))
    cos_lat = max(math.cos(reference), 1e-9)
    assignment = assignment_from_groups(groups, len(df))
    cells: list[dict[str, Any]] = []
    for row, region in enumerate(regions):
        polygon_xy = [(float(vertices[index, 0]), float(vertices[index, 1])) for index in region]
        polygon_xy = clip_polygon_rectangle(polygon_xy, min_x, max_x, min_y, max_y)
        if len(polygon_xy) < 3:
            continue
        polygon_latlon = [
            [float(y / 111_320.0), float(x / (111_320.0 * cos_lat))]
            for x, y in polygon_xy
        ]
        group = int(assignment[row])
        cells.append({
            "territory": group + 1,
            "row": row,
            "color": colors[group % len(colors)],
            "polygon": polygon_latlon,
        })
    return cells


def export_html(result: GenerationResult, output_path: Path, settings: Settings) -> None:
    df = result.data
    weights = df["N. famiglie"].to_numpy(int)
    xy = df[["_x", "_y"]].to_numpy(float)
    palette = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe", "#008080", "#e6beff", "#9a6324", "#fffac8", "#800000", "#aaffc3", "#808000", "#ffd8b1", "#000075"]
    assignment = assignment_from_groups(result.groups, len(df))
    critic_graph = build_refinement_graph(df, xy)
    anomaly_rows: set[int] = set()
    for row in range(len(df)):
        support: dict[int, float] = defaultdict(float)
        for other, weight in critic_graph.neighbors[row]:
            support[int(assignment[other])] += weight
        if not support:
            continue
        own = support.get(int(assignment[row]), 0.0)
        best_group, best = max(support.items(), key=lambda item: item[1])
        total = sum(support.values())
        if best_group != int(assignment[row]) and best > own * 1.5 and best / total > 0.52:
            anomaly_rows.add(row)

    territories = []
    for number, (group, block) in enumerate(zip(result.groups, result.group_blocks), start=1):
        metrics = group_metrics(group, weights, xy, result.model)
        ordered, _ = route_order(group, result.model)
        points = []
        for order_number, row_index in enumerate(ordered, start=1):
            row = df.loc[row_index]
            points.append({
                "row": int(row_index), "lat": float(row["lat"]), "lon": float(row["lon"]), "order": order_number,
                "address": row["Indirizzo completo"], "families": int(row["N. famiglie"]),
                "zone": row["Zona"], "porter": yes_porter(row["Portiere"]),
                "provider": row["Geocodifica"], "anomaly": int(row_index) in anomaly_rows,
            })
        territories.append({
            "territory": number, "total": metrics["total"], "block": block,
            "route_km": round(metrics["route_m"] / 1000, 3) if math.isfinite(metrics["route_m"]) else None,
            "walking_diameter_km": round(metrics["walking_diameter_m"] / 1000, 3) if math.isfinite(metrics["walking_diameter_m"]) else None,
            "quality": quality_label(metrics, settings), "color": palette[(number - 1) % len(palette)], "points": points,
        })
    cells = territory_voronoi_cells(df, result.groups, palette)
    center_lat = float(df["lat"].mean())
    center_lon = float(df["lon"].mean())
    payload = json.dumps(territories, ensure_ascii=False).replace("</", "<\\/")
    cell_payload = json.dumps(cells, ensure_ascii=False).replace("</", "<\\/")
    document = f"""<!doctype html><html lang='it'><head><meta charset='utf-8'><title>Territori V13</title>
<meta name='viewport' content='width=device-width,initial-scale=1'><link rel='stylesheet' href='https://unpkg.com/leaflet@1.9.4/dist/leaflet.css'>
<style>html,body,#map{{height:100%;margin:0;font-family:system-ui,sans-serif}}#panel{{position:absolute;z-index:1000;top:10px;right:10px;width:min(410px,calc(100vw - 30px));max-height:calc(100vh - 20px);overflow:auto;background:white;padding:12px;border-radius:10px;box-shadow:0 2px 16px #0004}}#layers{{display:grid;grid-template-columns:1fr 1fr;gap:5px;margin:9px 0}}#layers label{{font-size:13px}}.warning{{color:#a40000;font-weight:700}}.muted{{color:#555;font-size:12px}}</style></head>
<body><div id='map'></div><div id='panel'><b>Territori pedonali V13</b><div class='muted'>Le aree colorate mostrano il mosaico; le linee sono soltanto il percorso suggerito.</div><div id='layers'><label><input id='toggle-cells' type='checkbox' checked> Aree</label><label><input id='toggle-points' type='checkbox' checked> Civici</label><label><input id='toggle-routes' type='checkbox'> Percorsi</label><label><input id='toggle-anomalies' type='checkbox' checked> Anomalie</label></div><div id='info'>Tocca un'area o un civico.</div></div>
<script src='https://unpkg.com/leaflet@1.9.4/dist/leaflet.js'></script><script>
const data={payload};const cells={cell_payload};const map=L.map('map').setView([{center_lat},{center_lon}],12);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'© OpenStreetMap'}}).addTo(map);const bounds=[];const cellLayer=L.layerGroup().addTo(map);const pointLayer=L.layerGroup().addTo(map);const routeLayer=L.layerGroup();const anomalyLayer=L.layerGroup().addTo(map);const byTerritory=new Map(data.map(t=>[t.territory,t]));
function show(t){{document.getElementById('info').innerHTML=`<h3>Territorio ${{t.territory}}</h3>${{t.total}} famiglie · percorso ${{t.route_km??'?'}} km · diametro ${{t.walking_diameter_km??'?'}} km<br>${{t.quality}}<br><small>${{t.block}}</small>`;}}
for(const c of cells){{const t=byTerritory.get(c.territory);const polygon=L.polygon(c.polygon,{{color:'#ffffff',weight:.45,fillColor:c.color,fillOpacity:.28}}).addTo(cellLayer);polygon.on('click',()=>show(t));}}
for(const t of data){{const ll=t.points.map(p=>[p.lat,p.lon]);if(ll.length>1){{const line=L.polyline(ll,{{color:t.color,weight:4,opacity:.82}}).addTo(routeLayer);line.on('click',()=>show(t));}}for(const p of t.points){{bounds.push([p.lat,p.lon]);const marker=L.circleMarker([p.lat,p.lon],{{radius:p.porter?7:5,color:'#222',weight:1,fillColor:t.color,fillOpacity:.93}}).addTo(pointLayer);marker.bindTooltip(`T${{t.territory}} · ${{p.order}}. ${{p.address}}`);marker.on('click',()=>document.getElementById('info').innerHTML=`<h3>Territorio ${{t.territory}}</h3><b>${{p.order}}. ${{p.address}}</b><br>${{p.families}} famiglie · ${{p.zone}}<br>${{p.porter?'Portiere: feriale consigliato':'Nessun portiere'}}${{p.anomaly?'<br><span class="warning">Confine da osservare</span>':''}}<br><small>${{p.provider}}</small><hr>${{t.total}} famiglie · ${{t.route_km??'?'}} km · ${{t.quality}}<br><small>${{t.block}}</small>`);if(p.anomaly){{L.circleMarker([p.lat,p.lon],{{radius:10,color:'#d00000',weight:2,fill:false,dashArray:'3 3'}}).addTo(anomalyLayer);}}}}}}
function bindToggle(id,layer){{document.getElementById(id).addEventListener('change',e=>e.target.checked?layer.addTo(map):map.removeLayer(layer));}}bindToggle('toggle-cells',cellLayer);bindToggle('toggle-points',pointLayer);bindToggle('toggle-routes',routeLayer);bindToggle('toggle-anomalies',anomalyLayer);if(bounds.length)map.fitBounds(bounds,{{padding:[15,15]}});
</script></body></html>"""
    output_path.write_text(document, encoding="utf-8")


def write_log(result: GenerationResult, summary: pd.DataFrame, log_path: Path, input_path: Path, settings: Settings, config: Config) -> None:
    families_exported = int(sum(int(result.data.loc[group, "N. famiglie"].sum()) for group in result.groups))
    lines = [
        f"GENERAZIONE TERRITORI - V{VERSION}",
        f"Input: {input_path}",
        f"Configurazione: {config.name}",
        f"Vincoli: {settings.min_families}-{settings.max_families}; target {settings.target_families}",
        f"Modalità zone: {settings.zone_mode}",
        f"Grafo: {result.model.graph_source}",
        "",
        "INTEGRITÀ",
    ]
    for key, value in result.stats.items():
        lines.append(f"- {key}: {value}")
    lines.extend([
        f"- famiglie esportate: {families_exported}",
        f"- riconciliazione: {'OK' if families_exported == result.stats['families_valid'] else 'ERRORE'}",
        f"- territori: {len(result.groups)}",
        f"- territori OK: {int((summary['Stato'] == 'OK').sum())}",
        f"- civici indivisibili sopra massimo: {int(summary['Stato'].str.contains('INDIVISIBILE').sum())}",
        f"- territori fuori soglia non indivisibili: {int((summary['Stato'] == 'FUORI SOGLIA').sum())}",
        f"- percorso massimo: {summary['Percorso esterno km'].dropna().max():.3f} km",
        f"- diametro pedonale massimo: {summary['Diametro pedonale km'].dropna().max():.3f} km",
        "",
        "MODELLO PEDONALE",
    ])
    lines.extend(f"- {entry}" for entry in result.model.audit)
    lines.extend(["", "CORREZIONI INPUT", f"- {len(result.corrections)} correzioni registrate."])
    lines.extend(f"- riga {item['Riga Excel']}: {item['Indirizzo originale']} -> {item['Indirizzo corretto']}" for item in result.corrections)
    lines.extend(["", "PIANIFICAZIONE"])
    lines.extend(f"- {item['Azione']}: {item['Dettaglio']} => {item['Risultato']}" for item in result.planning_audit)
    lines.extend(["", "AVVISI"])
    lines.extend(f"- {warning}" for warning in result.warnings)
    if not result.warnings:
        lines.append("- Nessun avviso.")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")



def _territory_capacity_ok(group: Sequence[int], label: str, weights: np.ndarray) -> bool:
    total = int(weights[list(group)].sum())
    return (label.startswith("Territorio speciale:") or
            (len(group) == 1 and total > 200) or 110 <= total <= 200)


def repair_small_satellite_groups(
    groups: list[list[int]],
    blocks: list[str],
    df: pd.DataFrame,
    model: WalkingModel,
    planning_audit: list[dict[str, Any]],
    warnings: list[str],
) -> None:
    """Conservative capacity repair: no special groups or geometry bypassed.

    Satellites left after partitioning can carry very few families. Try attaching
    them only to an already-valid ordinary group if the entire resulting group
    remains valid under the same relaxed capacity AND walking-distance checks
    used by verify_result. No address is dropped, split, or duplicated.
    """
    weights = df["N. famiglie"].to_numpy(int)
    xy = df[["_x", "_y"]].to_numpy(float)
    while True:
        candidates: list[tuple[tuple[Any, ...], int, int, int]] = []
        for source, group in enumerate(groups):
            total = int(weights[group].sum())
            if not 0 < total < 110 or blocks[source].startswith("Territorio speciale:"):
                continue
            for target, recipient in enumerate(groups):
                if source == target or blocks[target].startswith("Territorio speciale:"):
                    continue
                if not _territory_capacity_ok(recipient, blocks[target], weights):
                    continue
                joint = list(recipient) + list(group)
                if not refinement_group_valid(joint, target, set(), weights, xy, model, 110, 200):
                    continue
                walk = model.distances_m[np.ix_(group, recipient)]
                min_walk = float(np.min(walk))
                if not math.isfinite(min_walk):
                    continue
                same_zone = bool(set(df.loc[group, "Zona"]) & set(df.loc[recipient, "Zona"]))
                same_street = bool(set(df.loc[group, "Via"].map(norm)) & set(df.loc[recipient, "Via"].map(norm)))
                # Prefer nearby, same-zone recipients but never override viability.
                rank = (0 if same_street else 1,
                        0 if same_zone else 1,
                        round(min_walk, 3), abs(int(weights[joint].sum()) - 150),
                        source, target)
                candidates.append((rank, source, target, total))
        if not candidates:
            break
        _, source, target, moved_total = min(candidates, key=lambda x: x[0])
        moved = list(groups[source])
        addresses = [display_text(x) for x in df.loc[moved, "Indirizzo completo"]]
        final_total = int(weights[groups[target]].sum()) + moved_total
        groups[target].extend(moved)
        warnings.append(
            f"RECUPERO SOTTOSOGLIA: {moved_total} famiglie ({'; '.join(addresses)}) "
            f"aggregate al gruppo {target + 1} con totale {final_total}; controllare la cartina."
        )
        planning_audit.append({
            "Azione": "Recupero satellite sottosoglia (vincoli pedonali rispettati)",
            "Dettaglio": "; ".join(addresses),
            "Risultato": f"da gruppo provvisorio {source + 1} a {target + 1}; totale destinatario {final_total}",
        })
        del groups[source]
        del blocks[source]


def save_capacity_diagnostics(
    result: GenerationResult, log_path: Path
) -> Path | None:
    """Write address-level diagnostics before the capacity check can raise."""
    weights = result.data["N. famiglie"].to_numpy(int)
    xy = result.data[["_x", "_y"]].to_numpy(float)
    problem_groups: list[dict[str, Any]] = []
    for i, group in enumerate(result.groups):
        label = result.group_blocks[i]
        if _territory_capacity_ok(group, label, weights):
            continue
        neighbors: list[dict[str, Any]] = []
        for j, target in enumerate(result.groups):
            if j == i or not target:
                continue
            distances = np.linalg.norm(xy[np.asarray(group)][:, None, :] - xy[np.asarray(target)][None, :, :], axis=2)
            nearest = float(np.min(distances))
            if nearest > 4500:
                continue
            total = int(weights[target].sum())
            combination = list(group) + list(target)
            neighbors.append({
                "territorio": j + 1,
                "etichetta": result.group_blocks[j],
                "famiglie": total,
                "distanza_aria_minima_m": round(nearest, 1),
                "totale_unione": total + int(weights[group].sum()),
                "unione_pedonale_valida": refinement_group_valid(
                    combination, j, set(), weights, xy, result.model, 110, 200
                ),
            })
        neighbors.sort(key=lambda item: item["distanza_aria_minima_m"])
        problem_groups.append({
            "territorio": i + 1,
            "famiglie": int(weights[group].sum()),
            "etichetta": label,
            "indirizzi": [{
                "riga_interna": int(row),
                "indirizzo": display_text(result.data.loc[row, "Indirizzo completo"]),
                "zona": display_text(result.data.loc[row, "Zona"]),
                "famiglie": int(weights[row]),
            } for row in group],
            "destinatari_vicini": neighbors[:8],
        })
    if not problem_groups:
        return None
    log_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = log_path.parent / "DIAGNOSI_TERRITORI_SOTTOSOGLIA.json"
    report_path.write_text(json.dumps({
        "stato": "GENERAZIONE_BLOCCATA_DA_VERIFICARE",
        "nota": "Il controllo finale NON e' stato disattivato; questi gruppi non sono validi per la stampa.",
        "territori_sottosoglia": problem_groups,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for item in problem_groups:
        print(f"DIAGNOSI TERRITORIO {item['territorio']}: {item['famiglie']} famiglie, {item['etichetta']}", flush=True)
        for address in item["indirizzi"]:
            print(f"  - {address['indirizzo']} ({address['famiglie']} famiglie; {address['zona']})", flush=True)
    print(f"Diagnosi salvata in: {report_path}", flush=True)
    return report_path


def verify_result(result: GenerationResult, settings: Settings) -> None:
    weights = result.data["N. famiglie"].to_numpy(int)
    xy = result.data[["_x", "_y"]].to_numpy(float)
    seen = [row for group in result.groups for row in group]
    if len(seen) != len(set(seen)):
        raise RuntimeError("Verifica fallita: almeno un indirizzo compare in più territori.")
    if set(seen) != set(range(len(result.data))):
        missing = sorted(set(range(len(result.data))) - set(seen))
        raise RuntimeError(f"Verifica fallita: {len(missing)} indirizzi non esportati.")
    expected = int(result.data["N. famiglie"].sum())
    exported = sum(int(weights[group].sum()) for group in result.groups)
    if expected != exported:
        raise RuntimeError(f"Verifica fallita: famiglie {exported} != {expected}.")
    for number, (group, block) in enumerate(zip(result.groups, result.group_blocks), start=1):
        total = int(weights[group].sum())
        if block.startswith("Territorio speciale:"):
            continue
        if len(group) == 1 and total > 200:
            continue
        if not (110 <= total <= 200):
            raise RuntimeError(f"Territorio {number}: {total} famiglie oltre i limiti rilassati V13 (110-200).")
        metrics = group_metrics(group, weights, xy, result.model)
        if (
            not math.isfinite(metrics["route_m"])
            or metrics["route_m"] > 3300.0
            or metrics["walking_diameter_m"] > 3000.0
            or metrics["straight_diameter_m"] > 3000.0
        ):
            raise RuntimeError(f"Territorio {number} non valido dopo rifinitura: {metrics}")

    # Passo C: il critico modulare è indipendente dal generatore e mantiene le
    # metriche in un vettore lessicografico. In modalità normale registra il
    # difetto per consentire la diagnosi della baseline; --strict impedisce di
    # esportare un risultato non approvabile.
    project_src = SCRIPT_DIR.parent / "src"
    if project_src.is_dir() and str(project_src) not in sys.path:
        sys.path.insert(0, str(project_src))
    try:
        from generatore_territori.topology import (
            TopologyValidationError,
            analyze_assignment as analyze_topology_assignment,
            assert_release_topology,
            build_topology_graph,
        )
    except ImportError as exc:
        if settings.strict_topology:
            raise RuntimeError(
                "Verifica topologica strict richiesta, ma il modulo modulare non è disponibile."
            ) from exc
        result.warnings.append(
            "Misuratore topologico modulare non disponibile; eseguiti solo i controlli legacy."
        )
        return

    assignment = assignment_from_groups(result.groups, len(result.data))
    topology_graph = build_topology_graph(
        xy,
        result.data["Via"],
        result.data["Civico"],
    )
    special_groups = {
        index
        for index, block in enumerate(result.group_blocks)
        if block.startswith("Territorio speciale:")
    }
    topology_report = analyze_topology_assignment(
        assignment,
        topology_graph,
        weights=weights,
        walking_distances_m=result.model.distances_m,
        target_families=settings.target_families,
        special_groups=special_groups,
    )
    vector = topology_report.error_vector.to_dict()
    result.stats["topology_error_vector"] = vector
    result.planning_audit.append({
        "Azione": "Verifica topologica indipendente",
        "Dettaglio": "Vettore lessicografico; territori speciali esclusi dai vincoli rigidi",
        "Risultato": json.dumps(vector, ensure_ascii=False, sort_keys=True),
    })
    try:
        assert_release_topology(topology_report)
    except TopologyValidationError as exc:
        if settings.strict_topology:
            raise RuntimeError(str(exc)) from exc
        result.warnings.append(f"NON APPROVABILE IN --strict: {exc}")


def run(args: argparse.Namespace) -> GenerationResult:
    settings = Settings(
        min_families=args.min_families,
        max_families=args.max_families,
        target_families=args.target_families,
        city=args.city,
        country=args.country,
        zone_mode=args.zone_mode,
        tomtom_key=args.tomtom_key or os.environ.get("TOMTOM_API_KEY", ""),
        nominatim_email=args.nominatim_email or os.environ.get("NOMINATIM_EMAIL", ""),
        allow_online_geocoding=args.online_geocoding,
        allow_suspicious=args.allow_suspicious,
        strict_topology=args.strict,
    )
    config_path = Path(args.config).resolve() if args.config else None
    config = load_config(config_path)
    input_path = Path(args.input).resolve()
    graph_path = Path(args.graph).resolve()
    if not graph_path.exists():
        raise FileNotFoundError(f"Grafo GraphML non trovato: {graph_path}")
    data, corrections, duplicate_audit, stats, warnings = prepare_input(input_path, args.sheet, config)
    data, geocode_audit, geocode_warnings = assign_coordinates(
        data, config, settings, Path(args.seed_cache).resolve() if args.seed_cache else None
    )
    warnings.extend(geocode_warnings)
    # Persistenza anticipata: la geocodifica è un artefatto costoso e deve
    # sopravvivere anche a errori successivi di pianificazione o configurazione.
    # In questo modo un rilancio non ripete centinaia di chiamate ai provider.
    save_coordinate_cache(Path(args.cache).resolve(), data)
    xy, _ = projected_xy(data["lat"].to_numpy(float), data["lon"].to_numpy(float))
    data["_x"] = xy[:, 0]
    data["_y"] = xy[:, 1]
    suspicious = detect_suspicious_coordinates(data, settings)
    if suspicious and not settings.allow_suspicious:
        preview = "\n- ".join(suspicious[:12])
        raise RuntimeError(
            f"Preflight geografico fallito: {len(suspicious)} coordinate sospette. "
            f"Correggere la configurazione/cache oppure rieseguire consapevolmente con "
            f"--allow-suspicious.\n- {preview}"
        )
    if suspicious:
        warnings.extend([f"ACCETTATA CON --allow-suspicious: {item}" for item in suspicious])
    model = build_walking_model(
        data, graph_path, Path(args.walking_cache).resolve(), settings, config_path, args.refresh_distances
    )
    groups, blocks, planning_audit, planning_warnings = plan_and_partition(data, config, settings, model)
    warnings.extend(planning_warnings)
    # Recupero conservativo dei satelliti: nessuna soglia o limite pedonale allentato.
    repair_small_satellite_groups(groups, blocks, data, model, planning_audit, warnings)
    result = GenerationResult(data, groups, blocks, model, corrections, duplicate_audit, geocode_audit, planning_audit, warnings, stats)
    save_capacity_diagnostics(result, Path(args.log).resolve())
    verify_result(result, settings)
    save_coordinate_cache(Path(args.cache).resolve(), data)
    output_path = Path(args.output).resolve()
    summary = export_excel(result, output_path, settings)
    export_html(result, Path(args.map_output).resolve(), settings)
    write_log(result, summary, Path(args.log).resolve(), input_path, settings, config)
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generatore territori pedonali V13 con rifinitura ricorsiva topologica.")
    parser.add_argument("input", help="File Excel sorgente")
    parser.add_argument("--sheet", default="Master indirizzi")
    parser.add_argument("--config", default=str(SCRIPT_DIR / "config_legacy_v13.json") if (SCRIPT_DIR / "config_legacy_v13.json").exists() else "")
    parser.add_argument("--graph", default=str(SCRIPT_DIR / "rete_pedonale_legacy_v13.graphml"))
    parser.add_argument("--seed-cache", default=str(SCRIPT_DIR / "geocodifica_cache_v13.sqlite") if (SCRIPT_DIR / "geocodifica_cache_v13.sqlite").exists() else "")
    parser.add_argument("--cache", default=str(SCRIPT_DIR / "geocodifica_cache_v13.sqlite"))
    parser.add_argument("--walking-cache", default=str(SCRIPT_DIR / "distanze_pedonali_v13.npz"))
    parser.add_argument("--output", default=str(SCRIPT_DIR / "Territori_generati_v13.xlsx"))
    parser.add_argument("--map-output", default=str(SCRIPT_DIR / "Territori_mappa_v13.html"))
    parser.add_argument("--log", default=str(SCRIPT_DIR / "Territori_generati_v13.log.txt"))
    parser.add_argument("--min-families", type=int, default=120)
    parser.add_argument("--max-families", type=int, default=180)
    parser.add_argument("--target-families", type=int, default=150)
    parser.add_argument("--zone-mode", choices=["soft", "strict", "ignore"], default="soft")
    parser.add_argument("--city", default="")
    parser.add_argument("--country", default="Italia")
    parser.add_argument("--tomtom-key", default="")
    parser.add_argument("--nominatim-email", default="")
    parser.add_argument("--online-geocoding", action="store_true")
    parser.add_argument("--refresh-distances", action="store_true")
    parser.add_argument("--allow-suspicious", action="store_true")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Blocca l'export se restano componenti urbane disconnesse o violazioni rigide.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        started = time.perf_counter()
        result = run(args)
        print(f"V13 completata: {len(result.groups)} territori, {int(result.data['N. famiglie'].sum())} famiglie, {time.perf_counter() - started:.1f} s.")
        print(f"Excel: {Path(args.output).resolve()}")
        print(f"Mappa: {Path(args.map_output).resolve()}")
        print(f"Log: {Path(args.log).resolve()}")
        return 0
    except Exception as exc:
        print(f"ERRORE V13: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
