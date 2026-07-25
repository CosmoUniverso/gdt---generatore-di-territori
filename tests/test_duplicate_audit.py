from __future__ import annotations

import pandas as pd


def test_same_zone_rows_merge_but_cross_zone_rows_remain(tmp_path, legacy_module) -> None:
    source = tmp_path / "duplicates.xlsx"
    pd.DataFrame(
        [
            ["Via Test 1", 10, "No", "Zona 1", "Via Test", 1, ""],
            ["Via Test 1", 5, "Sì", "Zona 1", "Via Test", 1, "seconda riga"],
            ["Via Test 1", 10, "No", "Zona 2", "Via Test", 1, ""],
            ["Via Vuota 2", 0, "No", "Zona 1", "Via Vuota", 2, ""],
        ],
        columns=[
            "Indirizzo completo",
            "N. famiglie",
            "Portiere",
            "Zona",
            "Via",
            "Civico",
            "Note",
        ],
    ).to_excel(source, sheet_name="Master indirizzi", index=False)

    data, _corrections, duplicate_audit, stats, warnings = legacy_module.prepare_input(
        source,
        "Master indirizzi",
        legacy_module.Config(),
    )

    assert stats == {
        "rows_input": 4,
        "rows_valid_before_merge": 3,
        "rows_after_merge": 2,
        "duplicates_merged_same_zone": 1,
        "families_valid": 25,
        "invalid_rows": 1,
        "cross_zone_duplicate_addresses": 1,
    }
    assert len(data) == 2
    assert sorted(data["N. famiglie"].tolist()) == [10, 15]
    assert len(duplicate_audit) == 1
    assert duplicate_audit[0]["Azione V13"] == "Mantenuto: nessuna cancellazione automatica"
    assert len(warnings) == 1
