"""Treino de candidatos com validação cruzada estratificada."""

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from purchase_intention.config.params import FeatureParams
from purchase_intention.evaluation.metrics import CV_SCORERS, summarize_cv
from purchase_intention.features.preprocessing import build_preprocessor
from purchase_intention.models.factory import ModelFactory, build_model_pipeline


@dataclass(frozen=True)
class CandidateResult:
    """Resultado de um candidato: pipeline treinado e métricas da validação cruzada."""

    name: str
    hyperparams: dict[str, Any]
    pipeline: Pipeline
    cv_metrics: dict[str, float]

    def score(self, metric: str) -> float:
        """Média da métrica de seleção na validação cruzada."""
        return self.cv_metrics[f"cv_{metric}_mean"]


class CandidateTrainer:
    """Avalia cada candidato por K-fold e depois o treina com todo o conjunto de treino."""

    def __init__(
        self, features: FeatureParams, factory: ModelFactory, folds: int, seed: int
    ) -> None:
        """Configura features, factory de modelos e o esquema de validação cruzada."""
        self._features = features
        self._factory = factory
        self._cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    def train(
        self, name: str, hyperparams: dict[str, Any], X: pd.DataFrame, y: pd.Series
    ) -> CandidateResult:
        """Valida o candidato por K-fold e devolve o pipeline ajustado no treino inteiro."""
        pipeline = self._new_pipeline(name, hyperparams)
        cv_results = cross_validate(pipeline, X, y, cv=self._cv, scoring=CV_SCORERS)
        pipeline.fit(X, y)
        return CandidateResult(name, hyperparams, pipeline, summarize_cv(cv_results))

    def _new_pipeline(self, name: str, hyperparams: dict[str, Any]) -> Pipeline:
        """Monta um pipeline novo (pré-processador + modelo) para o candidato."""
        estimator = self._factory.create(name, hyperparams)
        return build_model_pipeline(build_preprocessor(self._features), estimator)


def select_best(results: list[CandidateResult], metric: str) -> CandidateResult:
    """Escolhe o candidato com a maior média da métrica na validação cruzada."""
    return max(results, key=lambda result: result.score(metric))
