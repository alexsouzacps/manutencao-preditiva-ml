"""Fixtures dos testes.

Os testes não dependem da base real: geram dados sintéticos com a mesma estrutura e um
mecanismo de falha simples (potência fora da faixa). Assim rodam no CI sem download.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from predictive_maintenance.data import COLUMN_MAP


@pytest.fixture(scope="session")
def synthetic_csv(tmp_path_factory) -> str:
    rng = np.random.default_rng(0)
    n = 1500
    air = rng.normal(300, 2, n)
    process = air + rng.normal(10, 1, n)
    rpm = rng.normal(1540, 180, n).clip(1100, 2900)
    torque = rng.normal(40, 10, n).clip(3, 77)
    wear = rng.integers(0, 250, n)
    power = torque * rpm * 2 * np.pi / 60
    pwf = ((power < 3500) | (power > 9000)).astype(int)
    df = pd.DataFrame(
        {
            "udi": np.arange(1, n + 1),
            "product_id": [f"L{i}" for i in range(n)],
            "type": rng.choice(["L", "M", "H"], n, p=[0.6, 0.3, 0.1]),
            "air_temp_k": air.round(1),
            "process_temp_k": process.round(1),
            "rotational_speed_rpm": rpm.round(),
            "torque_nm": torque.round(1),
            "tool_wear_min": wear,
            "machine_failure": pwf,
            "twf": 0,
            "hdf": 0,
            "pwf": pwf,
            "osf": 0,
            "rnf": 0,
        }
    )
    reverse = {v: k for k, v in COLUMN_MAP.items()}
    path = tmp_path_factory.mktemp("data") / "ai4i2020.csv"
    df.rename(columns=reverse).to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


@pytest.fixture
def healthy_reading() -> dict:
    return {
        "type": "M",
        "air_temp_k": 300.0,
        "process_temp_k": 310.0,
        "rotational_speed_rpm": 1500,
        "torque_nm": 40.0,
        "tool_wear_min": 20,
    }


@pytest.fixture
def overpowered_reading() -> dict:
    # 75 Nm a 1300 rpm = ~10,2 kW: acima do limite de 9 kW da falha de potência.
    return {
        "type": "L",
        "air_temp_k": 300.0,
        "process_temp_k": 310.0,
        "rotational_speed_rpm": 1300,
        "torque_nm": 75.0,
        "tool_wear_min": 20,
    }
