"""Pré-processador do scikit-learn: o mesmo objeto é usado no treino e na inferência.

Só usa transformadores nativos do scikit-learn, para o modelo poder ser serializado
no formato seguro (skops) que o MLflow 3 adota por padrão.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from purchase_intention.config.params import FeatureParams


def _numeric_pipeline() -> Pipeline:
    """Imputa pela mediana e padroniza a escala."""
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])


def _categorical_pipeline() -> Pipeline:
    """Imputa pela moda e aplica one-hot; códigos como ``Browser=2`` viram categorias.

    ``handle_unknown="ignore"`` evita falha quando surge uma categoria nova em produção.
    """
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )


def build_preprocessor(features: FeatureParams) -> ColumnTransformer:
    """Monta o ColumnTransformer com um tratamento por tipo de coluna."""
    return ColumnTransformer(
        [
            ("numeric", _numeric_pipeline(), features.numeric),
            ("categorical", _categorical_pipeline(), features.categorical),
            ("boolean", "passthrough", features.boolean),
        ]
    )
