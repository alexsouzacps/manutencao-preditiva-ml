"""Métricas e escolha do limiar de decisão.

Com só ~3,4% de falhas, acurácia engana: um modelo que nunca prevê falha acerta 96,6%.
Por isso a comparação usa PR-AUC (average precision), e o limiar de alerta é escolhido
pelo custo de cada tipo de erro, não pelo 0,5 padrão.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class CostModel:
    """Custo relativo de cada erro.

    Falha não detectada = parada não planejada, peça perdida, possível dano ao
    equipamento. Alarme falso = uma inspeção desnecessária. A razão padrão de 10 para 1
    é uma hipótese de negócio documentada no README, e pode ser trocada no treino.
    """

    missed_failure: float = 10.0
    false_alarm: float = 1.0

    def total(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return float(fn * self.missed_failure + fp * self.false_alarm)


def best_threshold(y_true: np.ndarray, proba: np.ndarray, cost: CostModel) -> tuple[float, float]:
    """Varre limiares e devolve (limiar, custo) de menor custo total."""
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = [cost.total(y_true, (proba >= t).astype(int)) for t in thresholds]
    i = int(np.argmin(costs))
    return float(round(thresholds[i], 2)), float(costs[i])


@dataclass(frozen=True)
class Metrics:
    threshold: float
    pr_auc: float
    roc_auc: float
    precision: float
    recall: float
    f1: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int
    cost: float

    def as_dict(self) -> dict:
        return asdict(self)


def compute_metrics(
    y_true: np.ndarray, proba: np.ndarray, threshold: float, cost: CostModel
) -> Metrics:
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return Metrics(
        threshold=threshold,
        pr_auc=float(average_precision_score(y_true, proba)),
        roc_auc=float(roc_auc_score(y_true, proba)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        true_negatives=int(tn),
        false_positives=int(fp),
        false_negatives=int(fn),
        true_positives=int(tp),
        cost=cost.total(y_true, y_pred),
    )
