from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from purchase_intention.config.params import PipelineParams
from purchase_intention.config.settings import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITORS = ["Returning_Visitor", "New_Visitor", "Other"]


def make_sessions(n_rows: int = 400, seed: int = 0) -> pd.DataFrame:
    """Sessões sintéticas com o mesmo schema do Online Shoppers Intention."""
    rng = np.random.default_rng(seed)
    page_values = rng.exponential(5, n_rows)
    frame = pd.DataFrame(
        {
            "Administrative": rng.integers(0, 10, n_rows),
            "Administrative_Duration": rng.exponential(60, n_rows),
            "Informational": rng.integers(0, 5, n_rows),
            "Informational_Duration": rng.exponential(30, n_rows),
            "ProductRelated": rng.integers(1, 80, n_rows),
            "ProductRelated_Duration": rng.exponential(900, n_rows),
            "BounceRates": rng.uniform(0, 0.2, n_rows),
            "ExitRates": rng.uniform(0, 0.2, n_rows),
            "PageValues": page_values,
            "SpecialDay": rng.choice([0.0, 0.2, 0.6, 1.0], n_rows),
            "Month": rng.choice(MONTHS, n_rows),
            "OperatingSystems": rng.integers(1, 5, n_rows),
            "Browser": rng.integers(1, 8, n_rows),
            "Region": rng.integers(1, 9, n_rows),
            "TrafficType": rng.integers(1, 12, n_rows),
            "VisitorType": rng.choice(VISITORS, n_rows),
            "Weekend": rng.choice([True, False], n_rows),
        }
    )
    frame["Revenue"] = page_values + rng.normal(0, 2, n_rows) > 8
    return frame


@pytest.fixture
def sessions() -> pd.DataFrame:
    return make_sessions()


@pytest.fixture
def params() -> PipelineParams:
    return PipelineParams.from_yaml(PROJECT_ROOT / "configs" / "params.yaml")


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[PipelineParams, Settings]:
    """Projeto isolado em tmp_path: params reduzidos, dados sintéticos e MLflow em SQLite."""
    raw = yaml.safe_load((PROJECT_ROOT / "configs" / "params.yaml").read_text(encoding="utf-8"))
    raw["train"]["cv_folds"] = 3
    raw["train"]["candidates"] = {
        "logistic_regression": {"C": 1.0, "max_iter": 500},
        "random_forest": {"n_estimators": 20, "max_depth": 4},
    }
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "params.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    params = PipelineParams.from_yaml()
    params.data.raw_path.parent.mkdir(parents=True)
    make_sessions(300).to_csv(params.data.raw_path, index=False)
    settings = Settings(
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        experiment_name="test-experiment",
        registered_model_name="test-model",
        champion_alias="champion",
        log_level="WARNING",
    )
    return params, settings
