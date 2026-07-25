from __future__ import annotations

from datetime import datetime

import pandas as pd


def test_civic_text_recovers_excel_serial_date(legacy_module) -> None:
    assert legacy_module.civic_text(datetime(1900, 1, 2)) == "2"
    assert legacy_module.civic_text(pd.Timestamp("1900-01-02")) == "2"


def test_civic_text_does_not_rewrite_unrelated_dates(legacy_module) -> None:
    assert legacy_module.civic_text(datetime(2026, 7, 19)) == "2026-07-19 00:00:00"


def test_prepare_input_reconstructs_date_typed_civic(tmp_path, legacy_module) -> None:
    source = tmp_path / "date-civic.xlsx"
    pd.DataFrame(
        [
            {
                "Indirizzo completo": "Via Esempio 2",
                "N. famiglie": 20,
                "Portiere": "No",
                "Zona": "Zona Sintetica",
                "Via": "Via Esempio",
                "Civico": datetime(1900, 1, 2),
                "Note": "",
            }
        ]
    ).to_excel(source, sheet_name="Master indirizzi", index=False)

    data, corrections, duplicate_audit, stats, warnings = legacy_module.prepare_input(
        source,
        "Master indirizzi",
        legacy_module.Config(),
    )

    assert data.loc[0, "Civico"] == "2"
    assert data.loc[0, "Indirizzo completo"] == "Via Esempio 2"
    assert stats["families_valid"] == 20
    assert not corrections
    assert not duplicate_audit
    assert not warnings
