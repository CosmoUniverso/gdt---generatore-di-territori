from __future__ import annotations

import pandas as pd


def test_prepare_input_keeps_scale_units_separate(tmp_path, legacy_module) -> None:
    source = tmp_path / "territorial-units.xlsx"
    pd.DataFrame(
        [
            {
                "ID": "A-01",
                "Zona": "Zona 1",
                "Via": "Via Esempio",
                "Civico": "5",
                "Indirizzo completo": "Via Esempio 5 — Scale A–F",
                "Indirizzo geocodifica": "Via Esempio 5",
                "Unità territoriale": "Scale A–F",
                "N. famiglie": 104,
                "Portiere": "No",
                "Note": "",
            },
            {
                "ID": "A-02",
                "Zona": "Zona 1",
                "Via": "Via Esempio",
                "Civico": "5",
                "Indirizzo completo": "Via Esempio 5 — Scale G–M",
                "Indirizzo geocodifica": "Via Esempio 5",
                "Unità territoriale": "Scale G–M",
                "N. famiglie": 121,
                "Portiere": "No",
                "Note": "",
            },
        ]
    ).to_excel(source, sheet_name="Master indirizzi", index=False)

    data, _corrections, duplicate_audit, stats, warnings = legacy_module.prepare_input(
        source,
        "Master indirizzi",
        legacy_module.Config(),
    )

    assert len(data) == 2
    assert data["N. famiglie"].tolist() == [104, 121]
    assert data["Indirizzo completo"].tolist() == [
        "Via Esempio 5 — Scale A–F",
        "Via Esempio 5 — Scale G–M",
    ]
    assert data["Indirizzo geocodifica"].tolist() == ["Via Esempio 5", "Via Esempio 5"]
    assert data["Unità territoriale"].tolist() == ["Scale A–F", "Scale G–M"]
    assert stats["families_valid"] == 225
    assert not duplicate_audit
    assert not warnings


def test_assign_coordinates_uses_base_geocoding_address(tmp_path, legacy_module) -> None:
    source = tmp_path / "territorial-units.xlsx"
    pd.DataFrame(
        [
            {
                "Zona": "Zona 1",
                "Via": "Via Esempio",
                "Civico": "5",
                "Indirizzo completo": "Via Esempio 5 — Scale A–F",
                "Indirizzo geocodifica": "Via Esempio 5",
                "Unità territoriale": "Scale A–F",
                "N. famiglie": 104,
                "Portiere": "No",
                "Note": "",
            },
            {
                "Zona": "Zona 1",
                "Via": "Via Esempio",
                "Civico": "5",
                "Indirizzo completo": "Via Esempio 5 — Scale G–M",
                "Indirizzo geocodifica": "Via Esempio 5",
                "Unità territoriale": "Scale G–M",
                "N. famiglie": 121,
                "Portiere": "No",
                "Note": "",
            },
        ]
    ).to_excel(source, sheet_name="Master indirizzi", index=False)

    data, *_ = legacy_module.prepare_input(source, "Master indirizzi", legacy_module.Config())
    config = legacy_module.Config(
        manual_coordinates={legacy_module.norm("Via Esempio 5"): (45.4, 9.2)}
    )
    assigned, audit, warnings = legacy_module.assign_coordinates(
        data,
        config,
        legacy_module.Settings(),
        None,
    )

    assert assigned["lat"].tolist() == [45.4, 45.4]
    assert assigned["lon"].tolist() == [9.2, 9.2]
    assert [item["Indirizzo geocodifica"] for item in audit] == ["Via Esempio 5", "Via Esempio 5"]
    assert not warnings
