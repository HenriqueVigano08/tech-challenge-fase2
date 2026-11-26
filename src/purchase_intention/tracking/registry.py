"""Model Registry: registra versões e promove o campeão por alias.

Usa aliases (``@champion``) em vez dos antigos *stages* (Staging/Production),
depreciados desde o MLflow 2.9.
"""

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from purchase_intention.config.settings import Settings


class ModelRegistry:
    """Operações de registro e promoção de um modelo nomeado."""

    def __init__(self, settings: Settings) -> None:
        """Configura o cliente do MLflow para o modelo registrado nas settings."""
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        self._client = MlflowClient()
        self._name = settings.registered_model_name
        self._alias = settings.champion_alias

    def register(self, model_uri: str, tags: dict[str, str]) -> str:
        """Cria uma nova versão do modelo registrado e devolve o número da versão."""
        version = mlflow.register_model(model_uri=model_uri, name=self._name).version
        for key, value in tags.items():
            self._client.set_model_version_tag(self._name, version, key, value)
        return str(version)

    def champion_metric(self, metric: str) -> float | None:
        """Métrica de teste do campeão atual, ou ``None`` se ainda não houver campeão."""
        try:
            champion = self._client.get_model_version_by_alias(self._name, self._alias)
        except MlflowException:
            return None
        run_metrics = self._client.get_run(champion.run_id).data.metrics
        return run_metrics.get(f"test_{metric}")

    def promote(self, version: str) -> None:
        """Aponta o alias de campeão para a versão informada."""
        self._client.set_registered_model_alias(self._name, self._alias, version)


def should_promote(challenger: float, champion: float | None, min_improvement: float) -> bool:
    """Regra do gate: promove se não há campeão ou se o desafiante supera a margem."""
    return champion is None or challenger >= champion + min_improvement
