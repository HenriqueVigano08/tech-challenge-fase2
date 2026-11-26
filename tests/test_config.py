import pytest

from purchase_intention.config.settings import MissingSettingError, Settings


def test_params_load_all_feature_groups(params):
    assert len(params.features.all_columns) == 17
    assert params.data.target == "Revenue"
    assert params.train.selection_metric == "pr_auc"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///x.db")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "exp")
    monkeypatch.setenv("MLFLOW_REGISTERED_MODEL_NAME", "model")
    monkeypatch.setenv("MLFLOW_CHAMPION_ALIAS", "champion")
    settings = Settings.from_env()
    assert settings.experiment_name == "exp"


def test_settings_missing_variable_raises(monkeypatch):
    monkeypatch.setattr("purchase_intention.config.settings.load_dotenv", lambda: None)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(MissingSettingError):
        Settings.from_env()
