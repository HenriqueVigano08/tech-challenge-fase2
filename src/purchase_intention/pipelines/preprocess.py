"""Estágio ``preprocess``: valida, limpa e divide o dataset bruto em treino e teste."""

import pandas as pd

from purchase_intention.config.params import PipelineParams
from purchase_intention.data.cleaning import build_cleaning_pipeline
from purchase_intention.data.splitting import stratified_split
from purchase_intention.data.validation import (
    validate_binary_target,
    validate_non_negative,
    validate_required_columns,
)
from purchase_intention.utils.io import read_csv, write_csv
from purchase_intention.utils.log import get_logger
from purchase_intention.utils.reproducibility import set_global_seed

logger = get_logger(__name__)


def validate_raw(frame: pd.DataFrame, params: PipelineParams) -> None:
    """Aplica as validações de schema antes de qualquer transformação."""
    validate_required_columns(frame, [*params.features.all_columns, params.data.target])
    validate_binary_target(frame, params.data.target)
    validate_non_negative(frame, params.features.numeric)


def run(params: PipelineParams) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Executa o estágio e devolve (treino, teste) já gravados em disco."""
    set_global_seed(params.seed)
    raw = read_csv(params.data.raw_path)
    validate_raw(raw, params)
    clean = build_cleaning_pipeline(params.features, params.data.target)(raw)
    train, test = stratified_split(clean, params.data.target, params.data.test_size, params.seed)
    write_csv(train, params.data.train_path)
    write_csv(test, params.data.test_path)
    logger.info(
        "Bruto=%d | limpo=%d | treino=%d | teste=%d", len(raw), len(clean), len(train), len(test)
    )
    return train, test


def main() -> None:
    """Ponto de entrada usado pelo ``dvc.yaml``."""
    run(PipelineParams.from_yaml())


if __name__ == "__main__":
    main()
