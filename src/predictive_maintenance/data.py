"""Carga e limpeza da base AI4I 2020.

A base original usa nomes de coluna com unidades entre colchetes. Aqui eles viram
snake_case, e as colunas que vazariam o alvo (os modos de falha) ficam separadas.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"

COLUMN_MAP = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}

# Leituras disponíveis no momento da previsão.
SENSOR_COLUMNS = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
CATEGORICAL_COLUMNS = ["type"]
TARGET = "machine_failure"

# Modos de falha: só existem depois que a falha acontece. Usar como feature é vazamento.
FAILURE_MODES = ["twf", "hdf", "pwf", "osf", "rnf"]
IDENTIFIERS = ["udi", "product_id"]

PRODUCT_TYPES = ("L", "M", "H")


def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    """Lê o CSV original e padroniza os nomes das colunas."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Base não encontrada em {path}. Rode `python scripts/download_data.py` antes."
        )
    # utf-8-sig remove o BOM que vem no arquivo da UCI.
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.rename(columns=COLUMN_MAP)
    missing = set(COLUMN_MAP.values()) - set(df.columns)
    if missing:
        raise ValueError(f"Colunas esperadas ausentes: {sorted(missing)}")
    return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa as entradas do modelo e o alvo, descartando identificadores e modos de falha."""
    X = df[CATEGORICAL_COLUMNS + SENSOR_COLUMNS].copy()
    y = df[TARGET].astype(int)
    return X, y
