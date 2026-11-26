"""Configurações de infraestrutura lidas de variáveis de ambiente (arquivo .env)."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


class MissingSettingError(RuntimeError):
    """Variável de ambiente obrigatória não definida."""


def _require(name: str) -> str:
    """Lê uma variável de ambiente obrigatória, falhando com mensagem clara."""
    value = os.getenv(name)
    if not value:
        raise MissingSettingError(
            f"Variável de ambiente '{name}' não definida. Copie .env.example para .env."
        )
    return value


@dataclass(frozen=True)
class Settings:
    """Parâmetros de infraestrutura: tracking do MLflow e logging.

    Parâmetros de modelagem ficam em ``configs/params.yaml`` (versionados pelo DVC);
    aqui ficam apenas valores que mudam conforme o ambiente de execução.
    """

    mlflow_tracking_uri: str
    experiment_name: str
    registered_model_name: str
    champion_alias: str
    log_level: str

    @classmethod
    def from_env(cls) -> "Settings":
        """Carrega o ``.env`` (se existir) e monta as configurações."""
        load_dotenv()
        return cls(
            mlflow_tracking_uri=_require("MLFLOW_TRACKING_URI"),
            experiment_name=_require("MLFLOW_EXPERIMENT_NAME"),
            registered_model_name=_require("MLFLOW_REGISTERED_MODEL_NAME"),
            champion_alias=_require("MLFLOW_CHAMPION_ALIAS"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )
