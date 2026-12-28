import os
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

from waveletml import (
    CustomWaveletExpansionNetwork,
    Data,
    DataTransformer,
    GdWnnClassifier,
    GdWnnRegressor,
    MhaWnnClassifier,
    MhaWnnRegressor,
    EarlyStoppingCallback,
)
from waveletml.helpers.evaluator import get_metric_sklearn

X = pd.DataFrame(np.random.default_rng(42).normal(size=(40, 3)), columns=list("abc"))
Y = np.where(X.a > 0, "red", "blue")
BUDGET = {"epoch": 2, "pop_size": 6}


@pytest.mark.parametrize("cls", [GdWnnClassifier, MhaWnnClassifier, GdWnnRegressor, MhaWnnRegressor])
def test_sklearn(cls):
    classification = cls in (GdWnnClassifier, MhaWnnClassifier)
    kwargs = (
        {"epochs": 2, "valid_rate": None}
        if cls in (GdWnnClassifier, GdWnnRegressor)
        else {"optim_params": BUDGET}
    )
    model = cls(seed=0, verbose=False, wnn_type=CustomWaveletExpansionNetwork, **kwargs)
    assert is_classifier(model) == classification
    assert is_regressor(model) != classification
    with pytest.raises(NotFittedError):
        model.predict(X)
    pipe = Pipeline([("scale", DataTransformer("standard")), ("net", model)])
    y = Y if classification else X.a
    scores = cross_val_score(pipe, X, y, cv=2, error_score="raise")
    assert np.isfinite(scores).all()
    search = GridSearchCV(
        pipe,
        {"scale__scaling_methods": ["minmax", "standard"], "net__size_hidden": [4, 5]},
        cv=2,
        error_score="raise",
    )
    search.fit(X, y)
    net = search.best_estimator_["net"]
    assert isinstance(net.network_, CustomWaveletExpansionNetwork)
    assert search.predict(X[:1]).shape == (1,)
    assert net.n_features_in_ == 3
    if classification:
        proba = search.predict_proba(X)
        assert proba.shape == (len(y), 2)
        np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(search.predict(X), net.classes_[proba.argmax(axis=1)])


@pytest.mark.parametrize("mode", ["single", "swarm", "thread", "process"])
def test_mealpy_seed(mode):
    if mode == "process" and (os.cpu_count() or 1) < 3:
        pytest.skip("MEALPY requires at least three CPUs for two process workers")
    model = MhaWnnRegressor(
        seed=0,
        mode=mode,
        n_workers=2,
        verbose=False,
        optim_params={"epoch": 1, "pop_size": 5},
        lb=np.array([-1]),
    )
    model.fit(X, X.a)
    assert model.optimizer.mode == mode
    expected = model.predict(X)
    assert model.loss_train[-1] == pytest.approx(np.mean((expected - X.a.values) ** 2))
    other = clone(model).fit(X, X.a)
    np.testing.assert_array_equal(other.predict(X), expected)
    np.testing.assert_array_equal(other.loss_train, model.loss_train)


def test_refit_and_rng():
    callback = EarlyStoppingCallback(patience=1, min_delta=1e6)
    model = GdWnnClassifier(
        seed=0, verbose=False, epochs=4, callbacks=[callback], wnn_type="CustomWaveletExpansionNetwork"
    )
    state = torch.get_rng_state()
    model.fit(X, Y)
    expected = model.predict_proba(X)
    model.fit(X, Y)
    assert torch.equal(state, torch.get_rng_state())
    assert len(model.loss_train) == len(model.loss_valid_) == 2
    assert not callback.stop_training
    np.testing.assert_array_equal(model.predict_proba(X), expected)
    model.set_params(seed=1, valid_rate=None).fit(X, Y)
    assert model.loss_valid_ == []
    assert not np.array_equal(model.predict_proba(X), expected)


def test_metrics():
    model = MhaWnnClassifier(obj_name="CEL", optim_params=BUDGET, verbose=False).fit(X, Y)
    scores = model.scores(X, Y, ["BAS", "AUC", "CEL", "ECE", "APS"])
    proba = model.predict_proba(X)
    assert scores["AUC"] == pytest.approx(roc_auc_score(Y, proba[:, 1]))
    assert scores["CEL"] == pytest.approx(log_loss(Y, proba))
    assert scores["CEL"] == pytest.approx(model.loss_train[-1])
    assert get_metric_sklearn(metric_names=["CEL"])["CEL"](model, X, Y) == pytest.approx(-scores["CEL"])
    assert "WAPE" in MhaWnnRegressor.SUPPORTED_REG_OBJECTIVES


def test_data():
    data = Data(X, Y)
    train, test, yt, yv = data.split_train_test(stratify=Y, inplace=False)
    assert data.X_train is None and not set(train.index).intersection(test.index)
    assert len(yt) + len(yv) == len(Y)
    for options in (None, {"lmbda": 0.3}):
        z, transformer = Data.scale(train, "yeo-johnson", options)
        np.testing.assert_allclose(transformer.inverse_transform(z), train)
        assert transformer.transform(test).shape == test.shape
    assert Data.scale([[1, 2]])[0].shape == (1, 2)
    with pytest.raises(ValueError):
        DataTransformer(["minmax", "standard"], [{}]).fit(X)


def test_multiclass_metrics():
    from sklearn.metrics import f1_score

    y = np.arange(len(X)) % 3
    model = MhaWnnClassifier(obj_name="F1S", optim_params=BUDGET, verbose=False).fit(X, y)
    expected = f1_score(y, model.predict(X), average="weighted")
    assert model.loss_train[-1] == pytest.approx(expected)
    assert model.scores(X, y, ["F1S"])["F1S"] == pytest.approx(expected)


def test_transformer_preserves_feature_order():
    _, fitted = Data.scale(X)
    assert list(fitted.get_feature_names_out()) == list(X.columns)
    with pytest.raises(ValueError):
        fitted.transform(X[["b", "a", "c"]])
    with pytest.raises(ValueError):
        DataTransformer().fit(X.a)
    assert Data.scale(X.a)[0].shape == (len(X), 1)


@pytest.mark.parametrize("cls", [GdWnnRegressor, MhaWnnRegressor])
def test_regression_persistence_and_batch_consistency(cls, tmp_path):
    options = {"epochs": 3} if cls is GdWnnRegressor else {"optim_params": BUDGET}
    reg = cls(verbose=False, **options).fit(X, X[["a", "c"]])
    reg.save_model(tmp_path)
    restored = reg.load_model(tmp_path)
    pred = restored.predict(X)
    assert pred.dtype == np.float64
    np.testing.assert_allclose(pred, reg.predict(X))
    np.testing.assert_allclose(pred[:1], reg.predict(X[:1]), atol=1e-10)
    restored.save_y_predicted(X, X[["a", "c"]], tmp_path)
    assert pd.read_csv(tmp_path / "y_predicted.csv").shape == (40, 4)
