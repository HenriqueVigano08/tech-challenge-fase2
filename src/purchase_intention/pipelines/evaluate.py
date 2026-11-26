"""Estágio ``evaluate``: mede o modelo escolhido no conjunto de teste (nunca visto)."""

from purchase_intention.config.params import PipelineParams
from purchase_intention.config.settings import Settings
from purchase_intention.data.splitting import split_features_target
from purchase_intention.evaluation.metrics import classification_metrics
from purchase_intention.tracking.experiment import ExperimentTracker
from purchase_intention.utils.io import load_model, read_csv, read_json, write_json
from purchase_intention.utils.log import get_logger

logger = get_logger(__name__)


def evaluate_on_test(params: PipelineParams) -> dict[str, float]:
    """Calcula as métricas de teste do modelo salvo pelo estágio de treino."""
    model = load_model(params.artifacts.model_path)
    test_frame = read_csv(params.data.test_path)
    X, y = split_features_target(test_frame, params.features.all_columns, params.data.target)
    proba = model.predict_proba(X)[:, 1]
    return classification_metrics(y.to_numpy(), proba, params.decision_threshold)


def run(params: PipelineParams, settings: Settings) -> dict[str, float]:
    """Avalia, grava o JSON de métricas (DVC) e anexa as métricas ao run do MLflow."""
    metrics = evaluate_on_test(params)
    write_json(metrics, params.artifacts.test_metrics_path)
    selection = read_json(params.artifacts.selection_path)
    ExperimentTracker(settings).log_test_metrics(selection["run_id"], metrics)
    logger.info("Métricas de teste (%s): %s", selection["model_name"], metrics)
    return metrics


def main() -> None:
    """Ponto de entrada usado pelo ``dvc.yaml``."""
    run(PipelineParams.from_yaml(), Settings.from_env())


if __name__ == "__main__":
    main()
