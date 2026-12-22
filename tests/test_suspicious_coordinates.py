from __future__ import annotations

import numpy as np
import pandas as pd


def test_large_coordinate_shift_is_detected(legacy_module) -> None:
    near_x = np.arange(8, dtype=float) * 25.0
    frame = pd.DataFrame(
        {
            "Indirizzo completo": [f"Via Test {index + 1}" for index in range(9)],
            "Via": ["Via Test"] * 9,
            "Zona": ["Zona 1"] * 9,
            "_zone_norm": ["zona 1"] * 9,
            "_x": np.append(near_x, 8_600.0),
            "_y": np.zeros(9),
        }
    )

    alerts = legacy_module.detect_suspicious_coordinates(frame, legacy_module.Settings())

    assert alerts
    assert any("Via Test 9" in alert for alert in alerts)
    assert any("isola geografica" in alert.casefold() for alert in alerts)


def test_manual_verified_coordinate_is_not_blocked() -> None:
    import pandas as pd
    from territori.runtime.legacy_engine import Settings, detect_suspicious_coordinates

    frame = pd.DataFrame(
        [
            {"Via": "Via Prova", "Indirizzo completo": "Via Prova 1", "Zona": "Zona 1", "_zone_norm": "zona 1", "_x": 0.0, "_y": 0.0, "Geocodifica": "TomTom/V13"},
            {"Via": "Via Prova", "Indirizzo completo": "Via Prova 2", "Zona": "Zona 1", "_zone_norm": "zona 1", "_x": 20.0, "_y": 0.0, "Geocodifica": "TomTom/V13"},
            {"Via": "Via Prova", "Indirizzo completo": "Via Prova 99", "Zona": "Zona 1", "_zone_norm": "zona 1", "_x": 20000.0, "_y": 0.0, "Geocodifica": "CONFIG/V13 verificato"},
        ]
    )
    assert detect_suspicious_coordinates(frame, Settings()) == []
