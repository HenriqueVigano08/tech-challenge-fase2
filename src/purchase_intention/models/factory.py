"""Factory de classificadores: o nome no params.yaml vira um estimador configurado."""

from collections.abc import Mapping
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

_ESTIMATORS: dict[str, type[BaseEstimator]] = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
}


class UnknownModelError(KeyError):
    """Nome de modelo não registrado na factory."""


class ModelFactory:
    """Cria estimadores a partir de configuração, sempre com a mesma seed.

    Para adicionar um modelo novo basta registrá-lo em ``_ESTIMATORS``: o resto do
    pipeline não muda (princípio aberto/fechado).
    """

    def __init__(self, seed: int) -> None:
        """Guarda a seed aplicada a todo estimador que aceita ``random_state``."""
        self._seed = seed

    @staticmethod
    def available() -> list[str]:
        """Lista os nomes de modelos suportados."""
        return sorted(_ESTIMATORS)

    def create(self, name: str, hyperparams: Mapping[str, Any]) -> BaseEstimator:
        """Instancia o estimador ``name`` com os hiperparâmetros informados."""
        if name not in _ESTIMATORS:
            raise UnknownModelError(f"Modelo '{name}' desconhecido. Opções: {self.available()}")
        estimator_class = _ESTIMATORS[name]
        params = dict(hyperparams)
        if "random_state" in estimator_class().get_params():
            params["random_state"] = self._seed
        return estimator_class(**params)


def build_model_pipeline(preprocessor: ColumnTransformer, estimator: BaseEstimator) -> Pipeline:
    """Encadeia pré-processamento e modelo em um único artefato serializável."""
    return Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])
