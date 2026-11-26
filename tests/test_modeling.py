import numpy as np
import pytest

from purchase_intention.data.splitting import split_features_target
from purchase_intention.evaluation.metrics import classification_metrics
from purchase_intention.features.preprocessing import build_preprocessor
from purchase_intention.models.factory import ModelFactory, UnknownModelError
from purchase_intention.models.trainer import CandidateTrainer, select_best
from purchase_intention.tracking.registry import should_promote


def test_preprocessor_handles_unseen_category(sessions, params):
    X, _ = split_features_target(sessions, params.features.all_columns, "Revenue")
    preprocessor = build_preprocessor(params.features).fit(X)
    unseen = X.head(1).assign(Month="Jan", Browser=99)
    assert preprocessor.transform(unseen).shape[0] == 1


def test_factory_injects_seed():
    model = ModelFactory(seed=7).create("random_forest", {"n_estimators": 5})
    assert model.random_state == 7


def test_factory_rejects_unknown_model():
    with pytest.raises(UnknownModelError):
        ModelFactory(seed=0).create("svm_magico", {})


def test_metrics_for_perfect_ranking():
    y = np.array([0, 0, 1, 1])
    metrics = classification_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]), threshold=0.5)
    assert metrics["roc_auc"] == 1.0
    assert metrics["f1"] == 1.0


def test_trainer_returns_cv_metrics_and_best(sessions, params):
    X, y = split_features_target(sessions, params.features.all_columns, "Revenue")
    trainer = CandidateTrainer(params.features, ModelFactory(seed=42), folds=3, seed=42)
    results = [
        trainer.train("logistic_regression", {"max_iter": 500}, X, y),
        trainer.train("random_forest", {"n_estimators": 20}, X, y),
    ]
    assert "cv_pr_auc_mean" in results[0].cv_metrics
    assert select_best(results, "pr_auc").score("pr_auc") == max(r.score("pr_auc") for r in results)


def test_training_is_reproducible(sessions, params):
    X, y = split_features_target(sessions, params.features.all_columns, "Revenue")
    trainer = CandidateTrainer(params.features, ModelFactory(seed=42), folds=3, seed=42)
    first = trainer.train("random_forest", {"n_estimators": 20}, X, y)
    second = trainer.train("random_forest", {"n_estimators": 20}, X, y)
    assert first.cv_metrics == second.cv_metrics


@pytest.mark.parametrize(
    ("challenger", "champion", "expected"),
    [(0.7, None, True), (0.7, 0.6, True), (0.5, 0.6, False), (0.61, 0.6, False)],
)
def test_promotion_gate(challenger, champion, expected):
    assert should_promote(challenger, champion, min_improvement=0.02) is expected
