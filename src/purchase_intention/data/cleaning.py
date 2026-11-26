"""Transformações de limpeza como funções puras e componíveis.

Cada função recebe um DataFrame e devolve um novo, sem alterar a entrada; o
pipeline de limpeza é a composição dessas etapas (estilo funcional).
"""

from collections.abc import Callable
from functools import reduce

import pandas as pd

from purchase_intention.config.params import FeatureParams

CleaningStep = Callable[[pd.DataFrame], pd.DataFrame]


def drop_duplicate_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove sessões duplicadas e reinicia o índice."""
    return frame.drop_duplicates().reset_index(drop=True)


def booleans_to_int(columns: list[str]) -> CleaningStep:
    """Cria uma etapa que converte colunas booleanas (True/False) em 0/1."""

    def step(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(**{column: frame[column].astype(int) for column in columns})

    return step


def compose(*steps: CleaningStep) -> CleaningStep:
    """Compõe etapas de limpeza da esquerda para a direita."""
    return lambda frame: reduce(lambda acc, step: step(acc), steps, frame)


def build_cleaning_pipeline(features: FeatureParams, target: str) -> CleaningStep:
    """Monta a limpeza padrão do dataset de propensão de compra.

    Transformações que dependem de dados aprendidos (escala, one-hot) ficam no
    pré-processador do modelo, para serem aplicadas igualmente no treino e na inferência.
    """
    return compose(drop_duplicate_rows, booleans_to_int([*features.boolean, target]))
