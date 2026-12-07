"""Ablação: quanto as features físicas ajudam cada modelo?

Compara, na mesma validação cruzada, cada candidato com e sem as features derivadas.
Grava reports/ablation.csv.

Uso: python scripts/ablation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from predictive_maintenance.data import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    PRODUCT_TYPES,
    ROOT,
    SENSOR_COLUMNS,
    load_raw,
    split_features_target,
)
from predictive_maintenance.models import candidate_models  # noqa: E402


def without_physics(pipeline: Pipeline) -> Pipeline:
    raw_pre = ColumnTransformer(
        [
            ("type", OneHotEncoder(categories=[list(PRODUCT_TYPES)]), CATEGORICAL_COLUMNS),
            ("numeric", StandardScaler(), SENSOR_COLUMNS),
        ]
    )
    return Pipeline([("preprocess", raw_pre), ("model", pipeline.named_steps["model"])])


def main() -> None:
    X, y = split_features_target(load_raw())
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, pipe in candidate_models().items():
        if name == "baseline":
            continue
        kw = dict(cv=cv, scoring="average_precision", n_jobs=-1)
        with_f = cross_val_score(pipe, X_train, y_train, **kw).mean()
        without_f = cross_val_score(without_physics(pipe), X_train, y_train, **kw).mean()
        rows.append(
            {
                "model": name,
                "pr_auc_raw_sensors": round(float(without_f), 4),
                "pr_auc_with_physics": round(float(with_f), 4),
                "gain": round(float(with_f - without_f), 4),
            }
        )
        print(rows[-1])
    pd.DataFrame(rows).to_csv(ROOT / "reports" / "ablation.csv", index=False)


if __name__ == "__main__":
    main()
