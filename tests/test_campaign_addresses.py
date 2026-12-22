from __future__ import annotations

from pathlib import Path

import pandas as pd

from territori.campaign import export_campaign_workbook, prepare_campaign_dataframe


def _rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ID": "1092-01",
                "Zona": "Zona 6",
                "Via": "Via Privata Esempio",
                "Civico": "5",
                "Indirizzo completo": "Via Privata Esempio 5 — Scale A–F",
                "N. famiglie": 104,
                "Portiere": "No",
                "Note": "",
                "Unità territoriale": "Scale A–F",
                "Indirizzo geocodifica": "Via Privata Esempio 5",
                "Indirizzo campagna": "Via Privata Esempio 5",
                "Vincolo campagna": "INDIVISIBILE",
            },
            {
                "ID": "1092-02",
                "Zona": "Zona 6",
                "Via": "Via Privata Esempio",
                "Civico": "5",
                "Indirizzo completo": "Via Privata Esempio 5 — Scale G–M",
                "N. famiglie": 121,
                "Portiere": "Sì",
                "Note": "",
                "Unità territoriale": "Scale G–M",
                "Indirizzo geocodifica": "Via Privata Esempio 5",
                "Indirizzo campagna": "Via Privata Esempio 5",
                "Vincolo campagna": "INDIVISIBILE",
            },
            {
                "ID": "X-1",
                "Zona": "Zona 6",
                "Via": "Via Esempio",
                "Civico": "1",
                "Indirizzo completo": "Via Esempio 1 — Scala A",
                "N. famiglie": 20,
                "Portiere": "No",
                "Note": "",
                "Unità territoriale": "Scala A",
                "Indirizzo geocodifica": "Via Esempio 1",
                "Indirizzo campagna": "Via Esempio 1",
                "Vincolo campagna": "",
            },
            {
                "ID": "X-2",
                "Zona": "Zona 6",
                "Via": "Via Esempio",
                "Civico": "1",
                "Indirizzo completo": "Via Esempio 1 — Scala B",
                "N. famiglie": 30,
                "Portiere": "No",
                "Note": "",
                "Unità territoriale": "Scala B",
                "Indirizzo geocodifica": "Via Esempio 1",
                "Indirizzo campagna": "Via Esempio 1",
                "Vincolo campagna": "",
            },
        ]
    )


def test_campaign_collapses_only_explicit_indivisible_addresses() -> None:
    prepared = prepare_campaign_dataframe(_rows())

    assert prepared.stats == {
        "rows_input": 4,
        "rows_campaign": 3,
        "rows_collapsed": 1,
        "campaign_groups": 1,
        "families_input": 275,
        "families_campaign": 275,
    }
    merged = prepared.data.iloc[0]
    assert merged["Indirizzo completo"] == "Via Privata Esempio 5"
    assert merged["N. famiglie"] == 225
    assert merged["Unità territoriale"] == ""
    assert merged["Unità territoriali origine"] == "Scale A–F | Scale G–M"
    assert merged["Portiere"] == "Sì"
    assert prepared.data["Indirizzo completo"].tolist()[1:] == [
        "Via Esempio 1 — Scala A",
        "Via Esempio 1 — Scala B",
    ]


def test_campaign_export_preserves_families_and_writes_audit(tmp_path: Path) -> None:
    source = tmp_path / "source.xlsx"
    output = tmp_path / "campaign.xlsx"
    with pd.ExcelWriter(source) as writer:
        _rows().to_excel(writer, sheet_name="Master indirizzi", index=False)
        pd.DataFrame([["dato"]], columns=["Altro"]).to_excel(writer, sheet_name="Altro", index=False)

    stats = export_campaign_workbook(source, output)
    sheets = pd.read_excel(output, sheet_name=None)

    assert stats["families_campaign"] == 275
    assert set(sheets) == {"Master indirizzi", "Riepilogo campagna", "Raggruppamenti campagna"}
    assert int(sheets["Master indirizzi"]["N. famiglie"].sum()) == 275
    assert sheets["Raggruppamenti campagna"].loc[0, "Famiglie totali"] == 225
