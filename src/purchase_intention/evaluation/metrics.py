"""Métricas de classificação para um alvo desbalanceado (~15% de compras)."""

from collections.abc import Mapping

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Nome da métrica -> scorer do scikit-learn usado na validação cruzada.
CV_SCORERS: dict[str, str] = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
}


def classification_metrics(
    y_true: np.ndarray, proba: np.ndarray, threshold: float
) -> dict[str, float]:
    """Calcula métricas de ranking (AUCs) e de decisão (no limiar informado)."""
    predicted = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, predicted)),
    }


def summarize_cv(cv_results: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Resume o ``cross_validate`` em média e desvio padrão por métrica."""
    summary: dict[str, float] = {}
    for name in CV_SCORERS:
        scores = np.asarray(cv_results[f"test_{name}"])
        summary[f"cv_{name}_mean"] = float(scores.mean())
        summary[f"cv_{name}_std"] = float(scores.std())
    return summary
