from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd


FORMULA_ERRORS = ("#REF!", "#VALUE!", "#DIV/0!", "#NAME?", "#N/A")


def norm(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii").casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def canonical_civic(value: Any) -> str:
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


def row_identity(row: pd.Series) -> tuple[str, str, str]:
    return norm(row["Via"]), canonical_civic(row["Civico"]), norm(row["Zona"])


def load_output(path: Path) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    frames = pd.read_excel(path, sheet_name=None)
    territories: dict[int, pd.DataFrame] = {}
    for sheet_name, frame in frames.items():
        match = re.fullmatch(r"Territorio (\d{3})", sheet_name)
        if match:
            territories[int(match.group(1))] = frame
    return frames["Riepilogo"], territories


def assignment_from_output(
    data: pd.DataFrame,
    territories: dict[int, pd.DataFrame],
) -> np.ndarray:
    lookup: dict[tuple[str, str, str], int] = {}
    for internal_row, row in data.iterrows():
        identity = row_identity(row)
        if identity in lookup:
            raise AssertionError(f"Identità interna duplicata: {identity}")
        lookup[identity] = int(internal_row)

    assignment = np.full(len(data), -1, dtype=np.int32)
    missing = []
    duplicates = []
    for territory, frame in sorted(territories.items()):
        for _, row in frame.iterrows():
            identity = row_identity(row)
            internal_row = lookup.get(identity)
            if internal_row is None:
                missing.append(identity)
            elif assignment[internal_row] >= 0:
                duplicates.append(identity)
            else:
                assignment[internal_row] = territory - 1
    assert not missing, f"Righe output non riconciliate: {missing[:5]}"
    assert not duplicates, f"Righe output duplicate: {duplicates[:5]}"
    assert not np.any(assignment < 0), f"Righe input non assegnate: {np.flatnonzero(assignment < 0)[:10]}"
    return assignment


def disconnected_groups(
    module: Any,
    data: pd.DataFrame,
    assignment: np.ndarray,
    graph: Any,
    xy: np.ndarray,
) -> list[dict[str, Any]]:
    weights = data["N. famiglie"].to_numpy(int)
    output = []
    for group, ids in sorted(module.group_members(assignment).items()):
        components = module.refinement_components(ids, xy, graph.streets)
        if len(components) <= 1:
            continue
        details = []
        for component in components:
            details.append(
                {
                    "families": int(weights[component].sum()),
                    "addresses": [str(data.loc[row, "Indirizzo completo"]) for row in component],
                }
            )
        output.append(
            {
                "territory": int(group) + 1,
                "component_count": len(components),
                "components": details,
            }
        )
    return output


def assignment_hash(territories: dict[int, pd.DataFrame]) -> str:
    entries: list[tuple[tuple[str, str], int]] = []
    for territory, frame in sorted(territories.items()):
        for _, row in frame.iterrows():
            key = (norm(row["Indirizzo completo"]), norm(row["Zona"]))
            entries.append((key, territory))
    digest = hashlib.sha256()
    for key, territory in sorted(entries, key=lambda item: item[0]):
        digest.update(f"{key[0]}|{key[1]}|{territory}\n".encode())
    return digest.hexdigest()


def duplicate_assignment_keys(territories: dict[int, pd.DataFrame]) -> list[tuple[str, str]]:
    keys = []
    for frame in territories.values():
        keys.extend((norm(row["Indirizzo completo"]), norm(row["Zona"])) for _, row in frame.iterrows())
    return [key for key, count in Counter(keys).items() if count > 1]


def workbook_formula_errors(path: Path) -> list[tuple[str, str, Any]]:
    errors = []
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=False)
    for worksheet in workbook.worksheets:
        for row in worksheet.iter_rows():
            for cell in row:
                value = cell.value
                if cell.data_type == "e" or (
                    isinstance(value, str) and any(token in value for token in FORMULA_ERRORS)
                ):
                    errors.append((worksheet.title, cell.coordinate, value))
    workbook.close()
    return errors

