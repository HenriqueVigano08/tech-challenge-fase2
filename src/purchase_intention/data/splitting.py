"""Divisão treino/teste estratificada e separação de features e alvo."""

import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_split(
    frame: pd.DataFrame, target: str, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide em treino e teste mantendo a proporção de compras em cada parte."""
    train, test = train_test_split(
        frame, test_size=test_size, stratify=frame[target], random_state=seed
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def split_features_target(
    frame: pd.DataFrame, feature_columns: list[str], target: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa a matriz de features (na ordem esperada) do vetor alvo."""
    return frame[feature_columns], frame[target].astype(int)
