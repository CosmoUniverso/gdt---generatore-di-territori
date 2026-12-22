"""Test regressione per l'errore territorio 209: 1 famiglia."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from territori.runtime.legacy_engine import (
    GenerationResult, WalkingModel, Settings,
    repair_small_satellite_groups, save_capacity_diagnostics, verify_result,
)


def make_fixture(separated: bool = False):
    xy = np.array([[0., 0.], [10000. if separated else 75., 0.], [12000. if separated else 300., 0.]])
    dist = np.array([[0., 20000. if separated else 75., 300.],
                     [20000. if separated else 75., 0., 2000. if separated else 225.],
                     [20000. if separated else 300., 2000. if separated else 225., 0.]])
    df = pd.DataFrame({
        'Zona': ['Zona 1', 'Zona 1', 'Zona 2'],
        'Via': ['Via A', 'Via A', 'Via B'],
        'Civico': ['1', '2', '1'],
        'Indirizzo completo': ['Via A 1', 'Via A 2', 'Via B 1'],
        'N. famiglie': [1, 150, 140],
        '_x': xy[:,0], '_y': xy[:,1],
    })
    model = WalkingModel(dist, np.zeros_like(dist), np.zeros_like(dist), 'test', 'test')
    return df, model


def test_auto_attaches_small_satellite_only_when_all_limits_pass():
    df, model = make_fixture()
    groups = [[0], [1], [2]]
    labels = ['Satellite non assegnabile: Zona 1', 'Zona 1', 'Zona 2']
    audit, warnings = [], []
    repair_small_satellite_groups(groups, labels, df, model, audit, warnings)
    assert len(groups) == 2
    assert {tuple(sorted(g)) for g in groups} == {(0,1), (2,)}
    assert sum(df.loc[g, 'N. famiglie'].sum() for g in groups) == 291
    assert audit and warnings


def test_distant_satellite_is_not_force_attached(tmp_path: Path):
    df, model = make_fixture(separated=True)
    groups = [[0], [1], [2]]
    labels = ['Satellite non assegnabile: Zona 1', 'Zona 1', 'Zona 2']
    audit, warnings = [], []
    repair_small_satellite_groups(groups, labels, df, model, audit, warnings)
    assert groups == [[0], [1], [2]]
    result = GenerationResult(df, groups, labels, model, [], [], [], [], [], {})
    path = save_capacity_diagnostics(result, tmp_path / 'generazione.log.txt')
    assert path and path.exists()
    report = json.loads(path.read_text(encoding='utf-8'))
    assert report['territori_sottosoglia'][0]['indirizzi'][0]['indirizzo'] == 'Via A 1'
    assert report['territori_sottosoglia'][0]['famiglie'] == 1
