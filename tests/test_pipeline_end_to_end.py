"""Roda os quatro estágios em sequência num workspace isolado com MLflow em SQLite."""

from mlflow import MlflowClient

from purchase_intention.pipelines import evaluate, preprocess, register, train


def test_pipeline_runs_end_to_end_and_promotes_champion(workspace):
    params, settings = workspace

    preprocess.run(params)
    best = train.run(params, settings)
    metrics = evaluate.run(params, settings)
    result = register.run(params, settings)

    assert params.artifacts.model_path.exists()
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert result["promoted"] is True
    client = MlflowClient(settings.mlflow_tracking_uri)
    champion = client.get_model_version_by_alias(settings.registered_model_name, "champion")
    assert champion.tags["model_name"] == best.name


def test_second_registration_respects_gate(workspace):
    params, settings = workspace
    preprocess.run(params)
    train.run(params, settings)
    evaluate.run(params, settings)
    register.run(params, settings)

    second = register.run(params, settings)

    assert second["version"] == "2"
    assert second["promoted"] is True  # mesma métrica e margem 0.0 -> mantém a regra ">="
