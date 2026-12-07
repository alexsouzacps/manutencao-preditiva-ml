"""Modelos candidatos. Todos compartilham o mesmo pré-processamento.

A ideia é comparar famílias diferentes sob as mesmas condições:
- `baseline`: prevê sempre a proporção da classe. É o piso: qualquer modelo útil tem que
  passar dele.
- `logistic_regression`: linear e interpretável.
- `random_forest` e `hist_gradient_boosting`: árvores em conjunto, capturam limiares
  (como os das regras físicas de falha).
- `mlp`: rede neural densa (perceptron multicamadas).
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_COLUMNS, PRODUCT_TYPES, SENSOR_COLUMNS
from .features import ENGINEERED_COLUMNS, PhysicsFeatures

NUMERIC_COLUMNS = SENSOR_COLUMNS + ENGINEERED_COLUMNS


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "type",
                OneHotEncoder(categories=[list(PRODUCT_TYPES)], handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
        ]
    )


def make_pipeline(estimator) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", PhysicsFeatures()),
            ("preprocess", make_preprocessor()),
            ("model", estimator),
        ]
    )


def candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Devolve os pipelines candidatos, prontos para validação cruzada."""
    return {
        "baseline": make_pipeline(DummyClassifier(strategy="prior")),
        "logistic_regression": make_pipeline(
            LogisticRegression(class_weight="balanced", max_iter=2000)
        ),
        "random_forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "hist_gradient_boosting": make_pipeline(
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=400,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "mlp": make_pipeline(
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=1e-3,
                early_stopping=True,
                max_iter=500,
                random_state=random_state,
            )
        ),
    }
