from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
import unicodedata
from typing import Any, Iterable

import pandas as pd


CAMPAIGN_ADDRESS_COLUMN = "Indirizzo campagna"
CAMPAIGN_CONSTRAINT_COLUMN = "Vincolo campagna"
ORIGIN_IDS_COLUMN = "ID origine"
ORIGIN_UNITS_COLUMN = "Unità territoriali origine"
CAMPAIGN_INDIVISIBLE = "INDIVISIBILE"


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _norm(value: object) -> str:
    text = unicodedata.normalize("NFKD", _text(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _combine_unique(values: Iterable[object]) -> str:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = _text(value)
        key = _norm(text)
        if key and key not in seen:
            seen.add(key)
            result.append(text)
    return " | ".join(result)


def _is_indivisible(value: object) -> bool:
    return _norm(value) in {
        "indivisibile",
        "singolo indirizzo",
        "indirizzo unico",
        "si",
        "true",
        "1",
    }


def _porter(values: Iterable[object]) -> str:
    return "Sì" if any(_norm(value) in {"si", "s", "yes", "true", "1"} for value in values) else "No"


@dataclass(frozen=True)
class CampaignPreparation:
    data: pd.DataFrame
    audit: pd.DataFrame
    stats: dict[str, int]


def prepare_campaign_dataframe(frame: pd.DataFrame) -> CampaignPreparation:
    """Crea la vista campagna senza modificare la granularità ordinaria.

    Solo le righe marcate ``Vincolo campagna = INDIVISIBILE`` vengono
    raggruppate. Il raggruppamento usa ``Indirizzo campagna`` e ``Zona``;
    le righe non marcate restano separate anche quando condividono il civico.
    """

    required = {"Indirizzo completo", "N. famiglie", "Zona"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Colonne obbligatorie mancanti: " + ", ".join(missing))

    working = frame.copy()
    for column in (
        "ID",
        "Via",
        "Civico",
        "Portiere",
        "Note",
        "Unità territoriale",
        "Indirizzo geocodifica",
        CAMPAIGN_ADDRESS_COLUMN,
        CAMPAIGN_CONSTRAINT_COLUMN,
    ):
        if column not in working.columns:
            working[column] = ""

    working["N. famiglie"] = pd.to_numeric(working["N. famiglie"], errors="coerce")
    if working["N. famiglie"].isna().any() or (working["N. famiglie"] <= 0).any():
        raise ValueError("La vista campagna richiede valori positivi in 'N. famiglie'.")
    working["N. famiglie"] = working["N. famiglie"].round().astype(int)
    working[CAMPAIGN_ADDRESS_COLUMN] = [
        _text(campaign) or _text(ordinary)
        for campaign, ordinary in zip(
            working[CAMPAIGN_ADDRESS_COLUMN], working["Indirizzo completo"]
        )
    ]
    working["_campaign_indivisible"] = working[CAMPAIGN_CONSTRAINT_COLUMN].map(_is_indivisible)
    working["_campaign_key"] = working[CAMPAIGN_ADDRESS_COLUMN].map(_norm)
    working["_zone_key"] = working["Zona"].map(_norm)
    working["_order"] = range(len(working))

    records: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []
    consumed: set[int] = set()

    for (_, _), group in working.loc[working["_campaign_indivisible"]].groupby(
        ["_campaign_key", "_zone_key"], sort=False, dropna=False
    ):
        indexes = list(group.index)
        consumed.update(indexes)
        first = group.iloc[0]
        campaign_address = _text(first[CAMPAIGN_ADDRESS_COLUMN])
        origin_ids = _combine_unique(group["ID"])
        origin_units = _combine_unique(group["Unità territoriale"])
        notes = _combine_unique(group["Note"])
        marker = "CAMPAGNA: citofono/indirizzo indivisibile; unità territoriali ordinarie ricomposte."
        merged_notes = _combine_unique([notes, marker])

        record = {column: first[column] for column in frame.columns}
        record["ID"] = origin_ids or _text(first["ID"])
        record["Indirizzo completo"] = campaign_address
        record["Indirizzo geocodifica"] = _text(first["Indirizzo geocodifica"]) or campaign_address
        record["Unità territoriale"] = ""
        record["N. famiglie"] = int(group["N. famiglie"].sum())
        record["Portiere"] = _porter(group["Portiere"])
        record["Note"] = merged_notes
        record[CAMPAIGN_ADDRESS_COLUMN] = campaign_address
        record[CAMPAIGN_CONSTRAINT_COLUMN] = CAMPAIGN_INDIVISIBLE
        record[ORIGIN_IDS_COLUMN] = origin_ids
        record[ORIGIN_UNITS_COLUMN] = origin_units
        record["_order"] = int(group["_order"].min())
        records.append(record)

        audit_records.append(
            {
                "Indirizzo campagna": campaign_address,
                "Zona": _text(first["Zona"]),
                "Righe ordinarie ricomposte": int(len(group)),
                "ID origine": origin_ids,
                "Unità territoriali origine": origin_units,
                "Famiglie totali": int(group["N. famiglie"].sum()),
                "Esito": "Un solo indirizzo indivisibile per la campagna",
            }
        )

    for index, row in working.iterrows():
        if index in consumed:
            continue
        record = {column: row[column] for column in frame.columns}
        record[CAMPAIGN_ADDRESS_COLUMN] = _text(row[CAMPAIGN_ADDRESS_COLUMN])
        record[CAMPAIGN_CONSTRAINT_COLUMN] = (
            CAMPAIGN_INDIVISIBLE if bool(row["_campaign_indivisible"]) else _text(row[CAMPAIGN_CONSTRAINT_COLUMN])
        )
        record[ORIGIN_IDS_COLUMN] = _text(row["ID"])
        record[ORIGIN_UNITS_COLUMN] = _text(row["Unità territoriale"])
        record["_order"] = int(row["_order"])
        records.append(record)

    output = pd.DataFrame(records).sort_values("_order", kind="stable").drop(columns=["_order"])
    preferred = list(frame.columns)
    for column in (CAMPAIGN_ADDRESS_COLUMN, CAMPAIGN_CONSTRAINT_COLUMN, ORIGIN_IDS_COLUMN, ORIGIN_UNITS_COLUMN):
        if column not in preferred:
            preferred.append(column)
    output = output.reindex(columns=preferred)
    audit = pd.DataFrame(audit_records)
    stats = {
        "rows_input": int(len(frame)),
        "rows_campaign": int(len(output)),
        "rows_collapsed": int(len(frame) - len(output)),
        "campaign_groups": int(len(audit)),
        "families_input": int(working["N. famiglie"].sum()),
        "families_campaign": int(output["N. famiglie"].sum()),
    }
    if stats["families_input"] != stats["families_campaign"]:
        raise RuntimeError("Riconciliazione famiglie campagna fallita.")
    return CampaignPreparation(data=output, audit=audit, stats=stats)


def export_campaign_workbook(
    input_path: Path,
    output_path: Path,
    *,
    sheet_name: str = "Master indirizzi",
) -> dict[str, int]:
    sheets = pd.read_excel(input_path, sheet_name=None)
    if sheet_name not in sheets:
        raise ValueError(f"Foglio non trovato: {sheet_name}")
    prepared = prepare_campaign_dataframe(sheets[sheet_name])

    summary = pd.DataFrame(
        [
            ["Righe censimento ordinario", prepared.stats["rows_input"]],
            ["Righe operative campagna", prepared.stats["rows_campaign"]],
            ["Righe ricomposte", prepared.stats["rows_collapsed"]],
            ["Indirizzi indivisibili campagna", prepared.stats["campaign_groups"]],
            ["Famiglie conservate", prepared.stats["families_campaign"]],
        ],
        columns=["Voce", "Valore"],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        prepared.data.to_excel(writer, sheet_name=sheet_name, index=False)
        summary.to_excel(writer, sheet_name="Riepilogo campagna", index=False)
        if prepared.audit.empty:
            pd.DataFrame(
                [{"Esito": "Nessun raggruppamento campagna configurato"}]
            ).to_excel(writer, sheet_name="Raggruppamenti campagna", index=False)
        else:
            prepared.audit.to_excel(writer, sheet_name="Raggruppamenti campagna", index=False)

        workbook = writer.book
        workbook.set_properties(
            {
                "title": "Censimento operativo campagna",
                "subject": "Indirizzi indivisibili per campagna",
                "author": "Generatore Di Territori",
                "created": datetime(2000, 1, 1),
            }
        )
        header = workbook.add_format(
            {
                "bold": True,
                "font_color": "white",
                "bg_color": "#1F4E78",
                "border": 1,
                "align": "center",
                "valign": "vcenter",
            }
        )
        indivisible = workbook.add_format({"bg_color": "#FFF2CC", "font_color": "#7F6000"})
        frames = {
            sheet_name: prepared.data,
            "Riepilogo campagna": summary,
            "Raggruppamenti campagna": prepared.audit
            if not prepared.audit.empty
            else pd.DataFrame([{"Esito": "Nessun raggruppamento campagna configurato"}]),
        }
        for name, worksheet in writer.sheets.items():
            frame = frames[name]
            for column_index, column in enumerate(frame.columns):
                worksheet.write(0, column_index, column, header)
                values = frame[column].head(500).fillna("").astype(str).tolist()
                width = min(45, max(10, max([len(str(column)), *map(len, values)]) + 2))
                worksheet.set_column(column_index, column_index, width)
            worksheet.freeze_panes(1, 0)
            if len(frame) and len(frame.columns):
                worksheet.autofilter(0, 0, len(frame), len(frame.columns) - 1)
        if CAMPAIGN_CONSTRAINT_COLUMN in prepared.data.columns and len(prepared.data):
            worksheet = writer.sheets[sheet_name]
            column_index = prepared.data.columns.get_loc(CAMPAIGN_CONSTRAINT_COLUMN)
            worksheet.conditional_format(
                1,
                column_index,
                len(prepared.data),
                column_index,
                {
                    "type": "text",
                    "criteria": "containing",
                    "value": CAMPAIGN_INDIVISIBLE,
                    "format": indivisible,
                },
            )
    return prepared.stats
