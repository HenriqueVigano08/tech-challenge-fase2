"""Registro de experimentos no MLflow Tracking (um run por candidato)."""

from dataclasses import dataclass

import mlflow
import mlflow.sklearn
import pandas as pd

from purchase_intention.config.settings import Settings
from purchase_intention.models.trainer import CandidateResult

_EXAMPLE_ROWS = 5
# O MLflow 3 serializa com skops (formato seguro) e exige declarar tipos fora da lista
# padrão. Lista levantada com ``skops.io.get_untrusted_types`` para os três candidatos:
# ``numpy.dtype`` (atributos dos transformadores) e a estrutura de árvore do scikit-learn.
_SKOPS_TRUSTED_TYPES = ["numpy.dtype", "sklearn.tree._tree.Tree"]


@dataclass(frozen=True)
class LoggedRun:
    """Identificadores de um run registrado e do modelo que ele gerou."""

    run_id: str
    model_uri: str


class ExperimentTracker:
    """Fachada simples sobre o MLflow: o resto do código não importa ``mlflow``."""

    def __init__(self, settings: Settings) -> None:
        """Aponta o MLflow para o servidor/banco configurado e escolhe o experimento."""
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.experiment_name)

    def log_candidate(
        self, result: CandidateResult, X_train: pd.DataFrame, tags: dict[str, str]
    ) -> LoggedRun:
        """Cria um run com hiperparâmetros, métricas de CV, tags e o modelo treinado."""
        with mlflow.start_run(run_name=result.name) as run:
            mlflow.set_tags({"model_name": result.name, **tags})
            mlflow.log_params(result.hyperparams)
            mlflow.log_metrics(result.cv_metrics)
            model_info = mlflow.sklearn.log_model(
                sk_model=result.pipeline,
                name="model",
                input_example=X_train.head(_EXAMPLE_ROWS),
                skops_trusted_types=_SKOPS_TRUSTED_TYPES,
            )
        return LoggedRun(run_id=run.info.run_id, model_uri=model_info.model_uri)

    @staticmethod
    def log_test_metrics(run_id: str, metrics: dict[str, float]) -> None:
        """Acrescenta as métricas do conjunto de teste ao run do modelo escolhido."""
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({f"test_{name}": value for name, value in metrics.items()})
