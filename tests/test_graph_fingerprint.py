from __future__ import annotations

import pandas as pd


def _sample_data() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Indirizzo completo": "Via Test 1",
                "Zona": "Zona 1",
                "lat": 10.0,
                "lon": 20.0,
            }
        ]
    )


def test_graph_fingerprint_depends_on_content_not_path(tmp_path, legacy_module) -> None:
    first = tmp_path / "original.graphml"
    renamed = tmp_path / "renamed.graphml"
    first.write_bytes(b"same graph content")
    renamed.write_bytes(first.read_bytes())

    first_hash = legacy_module.address_hash(
        _sample_data(), first, legacy_module.Settings(), None
    )
    renamed_hash = legacy_module.address_hash(
        _sample_data(), renamed, legacy_module.Settings(), None
    )

    assert first_hash == renamed_hash


def test_graph_fingerprint_changes_with_content(tmp_path, legacy_module) -> None:
    first = tmp_path / "first.graphml"
    second = tmp_path / "second.graphml"
    first.write_bytes(b"graph A")
    second.write_bytes(b"graph B")

    assert legacy_module.address_hash(_sample_data(), first, legacy_module.Settings(), None) != legacy_module.address_hash(
        _sample_data(), second, legacy_module.Settings(), None
    )


def test_non_routing_strict_flag_does_not_invalidate_walking_cache(tmp_path, legacy_module) -> None:
    graph = tmp_path / "graph.graphml"
    graph.write_bytes(b"same graph content")

    normal = legacy_module.address_hash(
        _sample_data(), graph, legacy_module.Settings(strict_topology=False), None
    )
    strict = legacy_module.address_hash(
        _sample_data(), graph, legacy_module.Settings(strict_topology=True), None
    )
    assert normal == strict
