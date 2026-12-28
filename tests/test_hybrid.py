from copy import deepcopy
import pickle

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline

from waveletml import CustomWaveletDeepNetwork, DataTransformer, HybridWnnClassifier, HybridWnnRegressor

X = np.random.default_rng(42).normal(size=(40, 3))
BUDGET = {"epoch": 2, "pop_size": 6}


@pytest.mark.parametrize("mode", ["single", "thread"])
def test_winning_vector_is_first_gradient_step(mode):
    y = X[:, :2]
    reg = HybridWnnRegressor(
        epochs=1,
        batch_size=40,
        seed=0,
        verbose=False,
        valid_rate=0.25,
        optim="SGD",
        optim_params={"lr": 0.01},
        mha_params=BUDGET,
        mode=mode,
        n_workers=2,
        wnn_type=CustomWaveletDeepNetwork,
        size_hidden=(5, 3),
    ).fit(X, y)
    train, valid, yt, yv = train_test_split(X, y, test_size=0.25, random_state=0)
    net = deepcopy(reg.network_)
    net.set_weights(reg.initial_weights_)
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    opt.zero_grad()
    loss = torch.nn.functional.mse_loss(net(torch.tensor(train)), torch.tensor(yt))
    assert reg.best_fitness_ == pytest.approx(loss.item())
    assert reg.loss_train_[0] == pytest.approx(loss.item())
    loss.backward()
    opt.step()
    np.testing.assert_allclose(net.get_weights(), reg.network_.get_weights(), atol=1e-12)
    assert not np.array_equal(reg.initial_weights_, net.get_weights())
    assert reg.loss_valid_[0] == pytest.approx(np.mean((reg.predict(valid) - yv) ** 2))
    assert reg.search_mode_ == mode
    expected = reg.predict(X)
    assert np.all(np.diff(reg.search_history_) <= 0)
    np.testing.assert_array_equal(expected, reg.fit(X, y).predict(X))


@pytest.mark.parametrize("classes", [2, 3])
def test_hybrid_classifier(classes):
    labels = np.array(["a", "b", "c"])[np.arange(len(X)) % classes]
    clf = HybridWnnClassifier(epochs=2, mha_params=BUDGET, verbose=False, valid_rate=None)
    pipe = make_pipeline(DataTransformer(), clf)
    scores = cross_val_score(pipe, X, labels, cv=2, error_score="raise")
    assert np.isfinite(scores).all()
    fitted = clone(clf).fit(X, labels)
    proba = pickle.loads(pickle.dumps(fitted)).predict_proba(X)
    assert proba.shape == (len(X), classes)
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(fitted.classes_[proba.argmax(axis=1)], fitted.predict(X))
