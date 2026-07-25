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
