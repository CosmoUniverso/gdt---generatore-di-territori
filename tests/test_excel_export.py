from __future__ import annotations

import numpy as np
import pandas as pd

from tests.helpers import workbook_formula_errors


def _synthetic_result(module):
    data = pd.DataFrame(
        {
            "Zona": ["Zona A", "Zona A", "Zona B", "Zona B"],
            "Via": ["Via A", "Via A", "Via B", "Via B"],
            "Civico": [1, 2, 1, 2],
            "Indirizzo completo": ["Via A 1", "Via A 2", "Via B 1", "Via B 2"],
            "N. famiglie": [60, 60, 60, 60],
            "Portiere": ["", "", "", ""],
            "Note": ["", "", "", ""],
            "lat": [45.0, 45.0001, 45.01, 45.0101],
            "lon": [9.0, 9.0001, 9.01, 9.0101],
            "_x": [0.0, 10.0, 1_000.0, 1_010.0],
            "_y": [0.0, 0.0, 0.0, 0.0],
            "Geocodifica": ["sintetica"] * 4,
        }
    )
    distances = np.array(
        [
            [0.0, 10.0, 1_000.0, 1_010.0],
            [10.0, 0.0, 990.0, 1_000.0],
            [1_000.0, 990.0, 0.0, 10.0],
            [1_010.0, 1_000.0, 10.0, 0.0],
        ]
    )
    model = module.WalkingModel(
        distances_m=distances,
        actual_routes=np.ones((4, 4), dtype=bool),
        connector_m=np.zeros(4),
        graph_source="synthetic",
        address_hash="synthetic",
    )
    return module.GenerationResult(
        data=data,
        groups=[[0, 1], [2, 3]],
        group_blocks=["Sintetico A", "Sintetico B"],
        model=model,
        corrections=[],
        duplicate_audit=[],
        geocode_audit=[],
        planning_audit=[
            {"Azione": "Test", "Dettaglio": "stabile", "Risultato": "OK"}
        ],
        warnings=[],
        stats={},
    )


def test_excel_export_is_openable_and_byte_repeatable(legacy_module, tmp_path) -> None:
    result = _synthetic_result(legacy_module)
    first = tmp_path / "first.xlsx"
    second = tmp_path / "second.xlsx"

    legacy_module.export_excel(result, first, legacy_module.Settings())
    legacy_module.export_excel(result, second, legacy_module.Settings())

    assert workbook_formula_errors(first) == []
    assert first.read_bytes() == second.read_bytes()
    corrections = pd.read_excel(first, sheet_name="Correzioni input")
    assert corrections.loc[0, "Esito"] == "Nessuna correzione applicata"
