"""Validações de schema que protegem o pipeline de dados inesperados."""

import pandas as pd


class SchemaValidationError(ValueError):
    """O dataset não respeita o schema esperado pelo pipeline."""


def validate_required_columns(frame: pd.DataFrame, required: list[str]) -> None:
    """Garante que todas as colunas exigidas existem no DataFrame."""
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise SchemaValidationError(f"Colunas ausentes no dataset: {missing}")


def validate_binary_target(frame: pd.DataFrame, target: str) -> None:
    """Garante que o alvo é binário (classificação de propensão de compra)."""
    classes = set(frame[target].dropna().astype(int).unique())
    if not classes or not classes.issubset({0, 1}):
        raise SchemaValidationError(f"Alvo '{target}' deveria ser binário; classes: {classes}")


def validate_non_negative(frame: pd.DataFrame, columns: list[str]) -> None:
    """Contagens, durações e taxas de navegação nunca podem ser negativas."""
    negatives = [column for column in columns if (frame[column] < 0).any()]
    if negatives:
        raise SchemaValidationError(f"Valores negativos encontrados em: {negatives}")
