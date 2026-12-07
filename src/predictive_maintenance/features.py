"""Engenharia de features baseada nos mecanismos físicos de falha da base.

A documentação da AI4I 2020 descreve como cada modo de falha surge:
- HDF (dissipação de calor): diferença entre temperatura de processo e do ar abaixo de
  8,6 K com rotação abaixo de 1380 rpm.
- PWF (potência): potência mecânica abaixo de 3500 W ou acima de 9000 W.
- OSF (sobrecarga): desgaste x torque acima de 11000 (L), 12000 (M) ou 13000 (H) min·Nm.
- TWF (desgaste da ferramenta): desgaste entre 200 e 240 min.

As features abaixo dão ao modelo essas grandezas prontas, em vez de esperar que ele as
descubra sozinho a partir das leituras brutas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_COLUMNS = ["temp_diff_k", "power_w", "strain_min_nm"]


def add_physics_features(X: pd.DataFrame) -> pd.DataFrame:
    """Devolve uma cópia de X com as features derivadas."""
    out = X.copy()
    out["temp_diff_k"] = out["process_temp_k"] - out["air_temp_k"]
    angular_speed = out["rotational_speed_rpm"] * 2 * np.pi / 60
    out["power_w"] = out["torque_nm"] * angular_speed
    out["strain_min_nm"] = out["tool_wear_min"] * out["torque_nm"]
    return out


class PhysicsFeatures(BaseEstimator, TransformerMixin):
    """Transformer do scikit-learn que aplica `add_physics_features` dentro do pipeline.

    Ficar dentro do pipeline garante que treino e inferência (API) calculam as features
    exatamente do mesmo jeito.
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803 (convenção do scikit-learn)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        return add_physics_features(X)

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else []
        return np.array(base + ENGINEERED_COLUMNS, dtype=object)
