from __future__ import annotations

import numpy as np
import pandas as pd

from territori.runtime.legacy_engine import Config, apply_forced_address_attachments


def test_forced_attachment_removes_singleton_and_uses_nearest_territory() -> None:
    df = pd.DataFrame(
        {
            "Via": ["Via Esempio", "Via Esempio", "Via Secondaria"],
            "Civico": ["28", "50", "1"],
            "Indirizzo completo": ["Via Esempio 28", "Via Esempio 50", "Via Secondaria 1"],
            "N. famiglie": [1, 125, 130],
        }
    )
    # Row 0 is the automatically-created singleton group 2. Group 0 is the
    # nearest valid territory; group 1 is farther away.
    assignment = np.asarray([2, 0, 1], dtype=np.int32)
    xy = np.asarray([[0.0, 0.0], [915.0, 0.0], [1600.0, 0.0]])
    labels = {0: "Territorio ordinario", 1: "Territorio ordinario", 2: "Territorio speciale: nucleo isolato automatico"}
    special_groups = {2}
    config = Config(
        forced_address_attachments=[
            {
                "addresses": ["Via Esempio 28"],
                "strategy": "nearest_territory",
                "prefer_same_street": True,
                "exclude_special_targets": True,
                "max_distance_m": 1500,
                "mark_target_special": True,
                "label": "Territorio speciale: territorio ordinario con allegato rurale approvato",
                "reason": "Non creare un territorio autonomo per un solo civico isolato.",
            }
        ]
    )
    audit: list[dict] = []

    result = apply_forced_address_attachments(
        assignment,
        labels,
        special_groups,
        config,
        df,
        xy,
        audit,
    )

    assert assignment.tolist() == [0, 0, 1]
    assert 2 not in special_groups
    assert 2 not in labels
    assert 0 in special_groups
    assert result[0]["nearest_address"] == "Via Esempio 50"
    assert result[0]["distance_m"] == 915.0
    assert audit[0]["Azione"] == "Allegato geografico configurato"
