from copy import deepcopy
import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from waveletml import DataTransformer, MemeticWnnClassifier, MemeticWnnRegressor, CustomWaveletShortcutNetwork

X = np.random.default_rng(42).normal(size=(50, 3))
OPTIONS = dict(epochs=2, seed=0, verbose=False, mha_params={"epoch": 2, "pop_size": 6})


def test_reconstruct_search_and_refinement():
    y = X[:, :2]
    reg = MemeticWnnRegressor(
        size_hidden=((3,), (6, 3), (4, 3, 2)), local_steps=3, complexity_penalty=0.1, **OPTIONS
    ).fit(X, y)
    train, valid, yt, yv = train_test_split(X, y, test_size=0.2, random_state=0)
    net = deepcopy(reg.network_)
    assert reg.best_size_hidden_ == reg.size_hidden[reg.best_index_]
    assert tuple(layer.weights.shape[0] for layer in net.hidden_layers) == reg.best_size_hidden_
    assert net.get_weights_size() == reg.parameter_counts_[reg.best_index_]
    net.set_weights(reg.evolved_weights_)
    sgd = torch.optim.SGD(net.parameters(), lr=reg.local_lr)
    for _ in range(reg.local_steps):
        sgd.zero_grad()
        torch.nn.functional.mse_loss(net(torch.tensor(train)), torch.tensor(yt)).backward()
        sgd.step()
    np.testing.assert_allclose(net.get_weights(), reg.initial_weights_, atol=1e-12)
    loss = np.mean((net(torch.tensor(valid)).detach().numpy() - yv) ** 2)
    assert reg.best_fitness_ == pytest.approx(
        loss + 0.1 * net.get_weights_size() / max(reg.parameter_counts_)
    )
    assert reg.search_history_[-1] == pytest.approx(reg.best_fitness_)
    assert not np.array_equal(reg.network_.get_weights(), reg.initial_weights_)
    again = clone(reg).fit(X, y)
    np.testing.assert_array_equal(again.predict(X), reg.predict(X))


@pytest.mark.parametrize("classes", [2, 3])
def test_memetic_pipeline(classes):
    labels = np.array(["b", "c", "a"])[np.arange(len(X)) % classes]
    clf = MemeticWnnClassifier(
        wnn_type=CustomWaveletShortcutNetwork, size_hidden=[3, 6], valid_rate=None, **OPTIONS
    )
    pipe = Pipeline([("scale", DataTransformer()), ("net", clf)])
    result = GridSearchCV(pipe, {"net__local_steps": [1, 2]}, cv=2, error_score="raise").fit(X, labels)
    assert result.best_estimator_["net"].best_size_hidden_ in (3, 6)
    assert result.predict_proba(X).shape == (50, classes)
    assert set(result.predict(X)) <= set(labels)


def test_threaded_candidates_match_swarm():
    y = X[:, 0]
    reg = MemeticWnnRegressor(mode="swarm", **OPTIONS).fit(X, y)
    threaded = clone(reg).set_params(mode="thread", n_workers=2).fit(X, y)
    assert threaded.search_mode_ == "thread"
    np.testing.assert_allclose(threaded.search_history_, reg.search_history_)
    np.testing.assert_allclose(threaded.predict(X), reg.predict(X))


@pytest.mark.parametrize(
    "kwargs", [{"size_hidden": []}, {"local_steps": 0}, {"local_lr": 0}, {"complexity_penalty": -1}]
)
def test_bad_search_parameters(kwargs):
    with pytest.raises(ValueError):
        MemeticWnnRegressor(**OPTIONS, **kwargs).fit(X, X[:, 0])
