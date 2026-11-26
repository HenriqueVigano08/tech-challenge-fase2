"""Estágio ``register``: registra o modelo escolhido e o promove a campeão se passar no gate."""

from purchase_intention.config.params import PipelineParams
from purchase_intention.config.settings import Settings
from purchase_intention.tracking.registry import ModelRegistry, should_promote
from purchase_intention.utils.io import read_json, write_json
from purchase_intention.utils.log import get_logger

logger = get_logger(__name__)


def promote_if_better(
    registry: ModelRegistry,
    version: str,
    challenger: float,
    champion: float | None,
    min_improvement: float,
) -> bool:
    """Aplica o gate de promoção e move o alias de campeão quando aprovado."""
    promoted = should_promote(challenger, champion, min_improvement)
    if promoted:
        registry.promote(version)
    return promoted


def run(params: PipelineParams, settings: Settings) -> dict[str, str | bool]:
    """Cria a nova versão no Registry e a promove a campeã se passar no gate."""
    selection = read_json(params.artifacts.selection_path)
    metric = params.train.selection_metric
    challenger = read_json(params.artifacts.test_metrics_path)[metric]
    registry = ModelRegistry(settings)
    champion = registry.champion_metric(metric)
    tags = {"model_name": selection["model_name"], f"test_{metric}": f"{challenger:.4f}"}
    version = registry.register(selection["model_uri"], tags)
    promoted = promote_if_better(registry, version, challenger, champion, params.min_improvement)
    logger.info(
        "Versão %s | %s=%.4f | campeão=%s | promovido=%s",
        version,
        metric,
        challenger,
        champion,
        promoted,
    )
    return {"version": version, "promoted": promoted}


def main() -> None:
    """Ponto de entrada usado pelo ``dvc.yaml``."""
    params = PipelineParams.from_yaml()
    write_json(run(params, Settings.from_env()), params.artifacts.registry_path)


if __name__ == "__main__":
    main()
