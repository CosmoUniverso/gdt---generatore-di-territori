"""Adattatore rigoroso per gli Excel generati dal motore monolitico V13."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd


def _norm(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii").casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _canonical_civic(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, (date, datetime, pd.Timestamp)):
        if value.year == 1900 and value.month == 1:
            return str(value.day)
        return value.isoformat()
    text = str(value).strip()
    match = re.match(r"1900-01-(\d\d)", text)
    if match:
        return str(int(match.group(1)))
    if text.endswith(".0"):
        try:
            return str(int(float(text)))
        except ValueError:
            pass
    return text.casefold()


def _identity(row: pd.Series) -> tuple[str, str, str]:
    return _norm(row["Via"]), _canonical_civic(row["Civico"]), _norm(row["Zona"])


@dataclass(frozen=True)
class LegacyTerritoryOutput:
    path: Path
    summary: pd.DataFrame
    territory_sheets: dict[int, pd.DataFrame]
    assignment: np.ndarray
    groups: list[list[int]]
    special_groups: set[int]


def load_legacy_territory_output(data: pd.DataFrame, path: Path) -> LegacyTerritoryOutput:
    """Carica l'Excel e riconcilia ogni riga contro l'input normalizzato.

    Solleva un errore per righe mancanti, inattese o duplicate: l'adattatore non
    usa il solo testo dell'indirizzo perché i duplicati cross-zone sono validi.
    """

    resolved = Path(path).resolve()
    frames = pd.read_excel(resolved, sheet_name=None)
    if "Riepilogo" not in frames:
        raise ValueError("L'Excel non contiene il foglio Riepilogo")
    sheets: dict[int, pd.DataFrame] = {}
    for sheet_name, frame in frames.items():
        match = re.fullmatch(r"Territorio (\d{3})", sheet_name)
        if match:
            sheets[int(match.group(1))] = frame
    if not sheets:
        raise ValueError("L'Excel non contiene fogli Territorio NNN")

    lookup: dict[tuple[str, str, str], int] = {}
    for internal_row, row in data.reset_index(drop=True).iterrows():
        identity = _identity(row)
        if identity in lookup:
            raise ValueError(f"Identità interna duplicata: {identity}")
        lookup[identity] = int(internal_row)

    assignment = np.full(len(data), -1, dtype=np.int32)
    unexpected: list[tuple[str, str, str]] = []
    duplicate: list[tuple[str, str, str]] = []
    for territory_number, frame in sorted(sheets.items()):
        group = territory_number - 1
        for _, row in frame.iterrows():
            identity = _identity(row)
            internal_row = lookup.get(identity)
            if internal_row is None:
                unexpected.append(identity)
            elif assignment[internal_row] >= 0:
                duplicate.append(identity)
            else:
                assignment[internal_row] = group
    if unexpected:
        raise ValueError(f"Righe output non riconciliate: {unexpected[:5]}")
    if duplicate:
        raise ValueError(f"Righe output duplicate: {duplicate[:5]}")
    missing = np.flatnonzero(assignment < 0)
    if len(missing):
        raise ValueError(f"Righe input non assegnate: {missing[:10].tolist()}")

    members: dict[int, list[int]] = {}
    for row, raw_group in enumerate(assignment):
        members.setdefault(int(raw_group), []).append(row)
    groups = [members[group] for group in sorted(members)]
    summary = frames["Riepilogo"]
    special_numbers: set[int] = set()
    if {"Territorio", "Stato"}.issubset(summary.columns):
        special_numbers = set(
            summary.loc[
                summary["Stato"].astype(str).str.upper() == "SPECIALE GEOGRAFICO",
                "Territorio",
            ].astype(int)
        )
    return LegacyTerritoryOutput(
        path=resolved,
        summary=summary,
        territory_sheets=sheets,
        assignment=assignment,
        groups=groups,
        special_groups={number - 1 for number in special_numbers},
    )
