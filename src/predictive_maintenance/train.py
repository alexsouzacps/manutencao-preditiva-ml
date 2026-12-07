"""Treino de ponta a ponta: compara modelos, escolhe o limiar, avalia no teste e salva.

Uso:
    python -m predictive_maintenance.train
    python -m predictive_maintenance.train --missed-failure-cost 20 --false-alarm-cost 1

Fluxo:
1. Separa 20% da base como teste, estratificado. O teste só é olhado no fim.
2. Validação cruzada estratificada (5 dobras) no treino para comparar os candidatos por
   PR-AUC.
3. Com as probabilidades fora da dobra do melhor modelo, escolhe o limiar de menor custo.
4. Retreina o melhor modelo no treino inteiro e mede no teste com esse limiar.
5. Salva o artefato (pipeline + limiar + metadados), as métricas e os gráficos.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)

from . import __version__  # noqa: E402
from .data import (  # noqa: E402
    FAILURE_MODES,
    RAW_PATH,
    ROOT,
    TARGET,
    load_raw,
    split_features_target,
)
from .evaluation import CostModel, best_threshold, compute_metrics  # noqa: E402
from .models import candidate_models  # noqa: E402

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_PATH = MODELS_DIR / "model.joblib"

RANDOM_STATE = 42


def compare_models(X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold) -> pd.DataFrame:
    rows = []
    for name, pipeline in candidate_models(RANDOM_STATE).items():
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "recall": "recall"},
            n_jobs=-1,
        )
        rows.append(
            {
                "model": name,
                "pr_auc_mean": scores["test_pr_auc"].mean(),
                "pr_auc_std": scores["test_pr_auc"].std(),
                "roc_auc_mean": scores["test_roc_auc"].mean(),
                "recall_at_0_5": scores["test_recall"].mean(),
                "fit_time_s": scores["fit_time"].mean(),
            }
        )
        print(f"  {name:<24} PR-AUC {rows[-1]['pr_auc_mean']:.3f} ± {rows[-1]['pr_auc_std']:.3f}")
    return pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)


def plot_comparison(comparison: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    data = comparison.sort_values("pr_auc_mean")
    ax.barh(data["model"], data["pr_auc_mean"], xerr=data["pr_auc_std"], color="#3b6ea8")
    ax.set_xlabel("PR-AUC (validação cruzada, 5 dobras)")
    ax.set_title("Comparação de modelos")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_test_results(pipeline, X_test, y_test, proba, threshold, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=ax, name="modelo")
    ax.axhline(y_test.mean(), ls="--", color="grey", label="baseline (proporção de falhas)")
    ax.set_title("Precisão x revocação no teste")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(figures_dir / "pr_curve.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        (proba >= threshold).astype(int),
        display_labels=["sem falha", "falha"],
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title(f"Matriz de confusão (limiar {threshold:.2f})")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importances = pd.Series(result.importances_mean, index=X_test.columns).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(importances.index, importances.values, color="#3b6ea8")
    ax.set_xlabel("Queda de PR-AUC ao embaralhar a variável")
    ax.set_title("Importância por permutação (teste)")
    fig.tight_layout()
    fig.savefig(figures_dir / "permutation_importance.png", dpi=120)
    plt.close(fig)


def train(data_path: Path = RAW_PATH, cost: CostModel | None = None, out_dir: Path = ROOT) -> dict:
    cost = cost or CostModel()
    models_dir = out_dir / "models"
    reports_dir = out_dir / "reports"
    figures_dir = reports_dir / "figures"
    model_path = models_dir / "model.joblib"
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw(data_path)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Treino: {len(X_train)} linhas ({y_train.mean():.2%} falhas). Teste: {len(X_test)}.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print("Comparando modelos (validação cruzada):")
    comparison = compare_models(X_train, y_train, cv)
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False, float_format="%.4f")
    plot_comparison(comparison, figures_dir / "model_comparison.png")

    best_name = comparison.loc[0, "model"]
    best = candidate_models(RANDOM_STATE)[best_name]

    oof_proba = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold, oof_cost = best_threshold(y_train.to_numpy(), oof_proba, cost)
    print(f"Melhor modelo: {best_name}. Limiar de menor custo (fora da dobra): {threshold:.2f}")

    best.fit(X_train, y_train)
    test_proba = best.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test.to_numpy(), test_proba, threshold, cost)
    default_metrics = compute_metrics(y_test.to_numpy(), test_proba, 0.5, cost)

    plot_test_results(best, X_test, y_test, test_proba, threshold, figures_dir)

    # Revocação por modo de falha: mostra onde o modelo acerta e onde não tem como acertar.
    test_rows = df.loc[X_test.index].assign(alert=test_proba >= threshold)
    failed = test_rows[test_rows[TARGET] == 1]
    recall_by_mode = {
        mode: {
            "failures": int((failed[mode] == 1).sum()),
            "detected": int(failed.loc[failed[mode] == 1, "alert"].sum()),
        }
        for mode in FAILURE_MODES
    }
    no_mode = failed[failed[FAILURE_MODES].sum(axis=1) == 0]
    recall_by_mode["no_mode_label"] = {
        "failures": int(len(no_mode)),
        "detected": int(no_mode["alert"].sum()),
    }

    trained_at = datetime.now(UTC).isoformat(timespec="seconds")
    report = {
        "model": best_name,
        "package_version": __version__,
        "trained_at": trained_at,
        "data": {
            "rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "failure_rate": float(y.mean()),
        },
        "cost_model": {"missed_failure": cost.missed_failure, "false_alarm": cost.false_alarm},
        "threshold": threshold,
        "test_metrics_at_threshold": test_metrics.as_dict(),
        "test_metrics_at_0_5": default_metrics.as_dict(),
        "test_recall_by_failure_mode": recall_by_mode,
        "cv_comparison": comparison.round(4).to_dict(orient="records"),
    }
    (reports_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    joblib.dump(
        {
            "pipeline": best,
            "threshold": threshold,
            "model_name": best_name,
            "version": f"{__version__}+{trained_at}",
            "input_columns": list(X.columns),
        },
        model_path,
    )
    print(
        f"Teste (limiar {threshold:.2f}): PR-AUC {test_metrics.pr_auc:.3f} | "
        f"precisão {test_metrics.precision:.3f} | revocação {test_metrics.recall:.3f} | "
        f"FN {test_metrics.false_negatives} | FP {test_metrics.false_positives}"
    )
    print(f"Modelo salvo em {model_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=RAW_PATH)
    parser.add_argument("--missed-failure-cost", type=float, default=10.0)
    parser.add_argument("--false-alarm-cost", type=float, default=1.0)
    args = parser.parse_args()
    np.random.seed(RANDOM_STATE)
    train(args.data, CostModel(args.missed_failure_cost, args.false_alarm_cost))


if __name__ == "__main__":
    main()
