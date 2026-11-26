"""Estágio ``train``: treina os candidatos, registra cada um no MLflow e escolhe o melhor."""

from pathlib import Path

import pandas as pd

from purchase_intention.config.params import PipelineParams
from purchase_intention.config.settings import Settings
from purchase_intention.data.splitting import split_features_target
from purchase_intention.models.factory import ModelFactory
from purchase_intention.models.trainer import CandidateResult, CandidateTrainer, select_best
from purchase_intention.tracking.experiment import ExperimentTracker, LoggedRun
from purchase_intention.utils.io import read_csv, save_model, write_json
from purchase_intention.utils.log import get_logger
from purchase_intention.utils.reproducibility import file_md5, set_global_seed

logger = get_logger(__name__)


def train_candidates(
    params: PipelineParams, X: pd.DataFrame, y: pd.Series
) -> list[CandidateResult]:
    """Treina e valida todos os candidatos definidos em ``params.yaml``."""
    factory = ModelFactory(seed=params.seed)
    trainer = CandidateTrainer(params.features, factory, params.train.cv_folds, params.seed)
    return [
        trainer.train(name, hyperparams, X, y)
        for name, hyperparams in params.train.candidates.items()
    ]


def log_candidates(
    results: list[CandidateResult], X: pd.DataFrame, tags: dict[str, str], settings: Settings
) -> dict[str, LoggedRun]:
    """Registra um run no MLflow por candidato e devolve os runs por nome de modelo."""
    tracker = ExperimentTracker(settings)
    return {result.name: tracker.log_candidate(result, X, tags) for result in results}


def save_outputs(
    params: PipelineParams,
    best: CandidateResult,
    runs: dict[str, LoggedRun],
    results: list[CandidateResult],
) -> None:
    """Grava o modelo campeão, a seleção (run e URI) e as métricas de CV para o DVC."""
    save_model(best.pipeline, params.artifacts.model_path)
    selected_run = runs[best.name]
    write_json(
        {
            "model_name": best.name,
            "run_id": selected_run.run_id,
            "model_uri": selected_run.model_uri,
            "selection_metric": params.train.selection_metric,
        },
        params.artifacts.selection_path,
    )
    write_json({r.name: r.cv_metrics for r in results}, params.artifacts.cv_metrics_path)


def run(params: PipelineParams, settings: Settings) -> CandidateResult:
    """Executa o estágio de treino de ponta a ponta."""
    set_global_seed(params.seed)
    train_frame = read_csv(params.data.train_path)
    X, y = split_features_target(train_frame, params.features.all_columns, params.data.target)
    results = train_candidates(params, X, y)
    tags = {"train_data_md5": file_md5(Path(params.data.train_path)), "seed": str(params.seed)}
    runs = log_candidates(results, X, tags, settings)
    best = select_best(results, params.train.selection_metric)
    save_outputs(params, best, runs, results)
    logger.info(
        "Melhor modelo: %s (%s=%.4f)",
        best.name,
        params.train.selection_metric,
        best.score(params.train.selection_metric),
    )
    return best


def main() -> None:
    """Ponto de entrada usado pelo ``dvc.yaml``."""
    run(PipelineParams.from_yaml(), Settings.from_env())


if __name__ == "__main__":
    main()
