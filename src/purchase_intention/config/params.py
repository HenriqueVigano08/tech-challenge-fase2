"""Parâmetros do pipeline lidos de ``configs/params.yaml`` como objetos imutáveis."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PARAMS_PATH = Path("configs/params.yaml")


@dataclass(frozen=True)
class DataParams:
    """Localização dos dados e configuração do split."""

    raw_path: Path
    train_path: Path
    test_path: Path
    target: str
    test_size: float


@dataclass(frozen=True)
class FeatureParams:
    """Colunas de entrada agrupadas pelo tipo de tratamento."""

    numeric: list[str]
    categorical: list[str]
    boolean: list[str]

    @property
    def all_columns(self) -> list[str]:
        """Todas as colunas de entrada, na ordem esperada pelo modelo."""
        return [*self.numeric, *self.categorical, *self.boolean]


@dataclass(frozen=True)
class TrainParams:
    """Validação cruzada, métrica de seleção e hiperparâmetros dos candidatos."""

    cv_folds: int
    selection_metric: str
    candidates: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class ArtifactParams:
    """Caminhos dos artefatos gerados pelo pipeline."""

    model_path: Path
    selection_path: Path
    cv_metrics_path: Path
    test_metrics_path: Path
    registry_path: Path


@dataclass(frozen=True)
class PipelineParams:
    """Conjunto completo de parâmetros do pipeline."""

    seed: int
    data: DataParams
    features: FeatureParams
    train: TrainParams
    artifacts: ArtifactParams
    decision_threshold: float
    min_improvement: float

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_PARAMS_PATH) -> "PipelineParams":
        """Lê o YAML de parâmetros e converte cada seção na sua dataclass."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            seed=int(raw["seed"]),
            data=DataParams(**_with_paths(raw["data"], suffix="_path")),
            features=FeatureParams(**raw["features"]),
            train=TrainParams(**raw["train"]),
            artifacts=ArtifactParams(**_with_paths(raw["artifacts"], suffix="_path")),
            decision_threshold=float(raw["evaluate"]["decision_threshold"]),
            min_improvement=float(raw["register"]["min_improvement"]),
        )


def _with_paths(section: dict[str, Any], suffix: str) -> dict[str, Any]:
    """Converta em ``Path`` os valores cujas chaves terminam com ``suffix``."""
    return {key: Path(value) if key.endswith(suffix) else value for key, value in section.items()}
