from __future__ import annotations

import pytest


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Via D'Esempio", "via d esempio"),
        ("  VIA   DELLE ROSE ", "via delle rose"),
        ("Viale Alfa Beta", "viale alfa-beta"),
    ],
)
def test_norm_is_case_accent_and_punctuation_insensitive(legacy_module, left, right) -> None:
    assert legacy_module.norm(left) == legacy_module.norm(right)
