import math

import numpy as np
import pandas as pd
import pytest

from predictive_maintenance.data import (
    FAILURE_MODES,
    IDENTIFIERS,
    load_raw,
    split_features_target,
)
from predictive_maintenance.evaluation import CostModel, best_threshold, compute_metrics
from predictive_maintenance.features import ENGINEERED_COLUMNS, add_physics_features


def test_load_raw_renames_columns_and_strips_bom(synthetic_csv):
    df = load_raw(synthetic_csv)
    assert "udi" in df.columns  # sem o BOM, a primeira coluna seria "﻿UDI"
    assert "machine_failure" in df.columns


def test_load_raw_explains_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        load_raw(tmp_path / "nao_existe.csv")


def test_features_exclude_leakage_and_identifiers(synthetic_csv):
    X, y = split_features_target(load_raw(synthetic_csv))
    for col in FAILURE_MODES + IDENTIFIERS + ["machine_failure"]:
        assert col not in X.columns
    assert set(y.unique()) <= {0, 1}


def test_physics_features_values():
    X = pd.DataFrame(
        {
            "air_temp_k": [300.0],
            "process_temp_k": [310.5],
            "rotational_speed_rpm": [1500.0],
            "torque_nm": [40.0],
            "tool_wear_min": [100.0],
        }
    )
    out = add_physics_features(X)
    assert set(ENGINEERED_COLUMNS) <= set(out.columns)
    assert out.loc[0, "temp_diff_k"] == pytest.approx(10.5)
    assert out.loc[0, "power_w"] == pytest.approx(40 * 1500 * 2 * math.pi / 60)
    assert out.loc[0, "strain_min_nm"] == pytest.approx(4000)
    assert "power_w" not in X.columns  # não altera a entrada


def test_best_threshold_prefers_recall_when_misses_are_expensive():
    y = np.array([0, 0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.45, 0.4, 0.9])
    expensive_miss, _ = best_threshold(y, proba, CostModel(missed_failure=10, false_alarm=1))
    cheap_miss, _ = best_threshold(y, proba, CostModel(missed_failure=1, false_alarm=10))
    assert expensive_miss <= 0.4  # aceita um alarme falso para pegar as duas falhas
    assert cheap_miss > expensive_miss


def test_compute_metrics_confusion_counts():
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.8, 0.7, 0.2])
    m = compute_metrics(y, proba, 0.5, CostModel(10, 1))
    assert (m.true_negatives, m.false_positives, m.false_negatives, m.true_positives) == (
        1,
        1,
        1,
        1,
    )
    assert m.cost == 11
