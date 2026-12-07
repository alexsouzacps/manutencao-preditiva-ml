"""Análise exploratória: gera reports/eda.md e os gráficos em reports/figures/.

Uso: python scripts/eda.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from predictive_maintenance.data import (  # noqa: E402
    FAILURE_MODES,
    ROOT,
    SENSOR_COLUMNS,
    TARGET,
    load_raw,
)
from predictive_maintenance.features import add_physics_features  # noqa: E402

FIGURES = ROOT / "reports" / "figures"
MODE_LABELS = {
    "twf": "TWF desgaste da ferramenta",
    "hdf": "HDF dissipação de calor",
    "pwf": "PWF potência",
    "osf": "OSF sobrecarga",
    "rnf": "RNF aleatória",
}


def pct(x: float) -> str:
    """Percentual no formato brasileiro: 0.0339 -> '3,39%'."""
    return f"{x:.2%}".replace(".", ",")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = add_physics_features(load_raw())
    failure = df[TARGET] == 1
    any_mode = df[FAILURE_MODES].sum(axis=1) > 0

    lines = ["# Análise exploratória da base AI4I 2020", ""]
    lines += [
        "Gerado por `scripts/eda.py`.",
        "",
        "## Tamanho e desbalanceamento",
        "",
        f"- {len(df):_} leituras e {df.shape[1]} colunas (com as derivadas); "
        f"valores ausentes: {int(df.isna().sum().sum())}.".replace("_", "."),
        f"- Falhas: {int(failure.sum())} ({pct(failure.mean())}). Um modelo que nunca prevê "
        "falha acertaria mais de 96% e seria inútil: por isso a métrica principal é PR-AUC.",
        "",
        "Proporção por tipo de produto (L = baixa, M = média, H = alta qualidade):",
        "",
        "| Tipo | Leituras | Taxa de falha |",
        "|---|---|---|",
    ]
    for t, g in df.groupby("type"):
        lines.append(f"| {t} | {len(g)} | {pct(g[TARGET].mean())} |")

    lines += ["", "## Modos de falha", "", "| Modo | Ocorrências |", "|---|---|"]
    for m in FAILURE_MODES:
        lines.append(f"| {MODE_LABELS[m]} | {int(df[m].sum())} |")
    lines += [
        "",
        "Os modos **não** entram no modelo: só são conhecidos depois da falha "
        "(seria vazamento do alvo).",
        "",
        "## Inconsistências do rótulo",
        "",
        f"- Falha marcada sem nenhum modo: {int((failure & ~any_mode).sum())} linhas.",
        f"- Modo marcado sem falha: {int((~failure & any_mode).sum())} linhas "
        f"(todas RNF: {int((~failure & any_mode & (df['rnf'] == 1)).sum())}).",
        "- A RNF é, por definição da base, aleatória (0,1% de chance em qualquer leitura). "
        "Nenhum modelo consegue prevê-la a partir dos sensores: é um teto natural da revocação.",
        "",
        'Decisão: manter o rótulo `machine_failure` como está, sem "corrigir" a base, e '
        "documentar o efeito na avaliação.",
        "",
        "## Distribuições: com e sem falha",
        "",
        "![Distribuições](figures/eda_distributions.png)",
        "",
        "## Regiões de falha",
        "",
        "Rotação x torque, com as falhas em destaque. As falhas se concentram nos extremos "
        "de potência (torque alto com rotação baixa, e o inverso), que é o mecanismo da PWF. "
        "Isso motivou as features derivadas `power_w`, `temp_diff_k` e `strain_min_nm` "
        "(ver `src/predictive_maintenance/features.py`).",
        "",
        "![Rotação x torque](figures/eda_speed_torque.png)",
        "",
    ]

    cols = SENSOR_COLUMNS + ["temp_diff_k", "power_w", "strain_min_nm"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, col in zip(axes.flat, cols, strict=False):
        ax.hist(df.loc[~failure, col], bins=40, density=True, alpha=0.6, label="sem falha")
        ax.hist(df.loc[failure, col], bins=40, density=True, alpha=0.6, label="falha")
        ax.set_title(col, fontsize=9)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_distributions.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(
        df.loc[~failure, "rotational_speed_rpm"],
        df.loc[~failure, "torque_nm"],
        s=3,
        alpha=0.25,
        color="#9aa5b1",
        label="sem falha",
    )
    ax.scatter(
        df.loc[failure, "rotational_speed_rpm"],
        df.loc[failure, "torque_nm"],
        s=10,
        color="#c0392b",
        label="falha",
    )
    ax.set_xlabel("Rotação (rpm)")
    ax.set_ylabel("Torque (Nm)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_speed_torque.png", dpi=110)
    plt.close(fig)

    (ROOT / "reports" / "eda.md").write_text("\n".join(lines), encoding="utf-8")
    print("reports/eda.md gerado")


if __name__ == "__main__":
    main()
