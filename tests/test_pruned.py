from copy import deepcopy
import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from waveletml import DataTransformer, PrunedWnnClassifier, PrunedWnnRegressor

X = np.random.default_rng(42).normal(size=(60, 3))
OPTS = dict(
    epochs=2,
    seed=0,
    verbose=False,
    mha_params={"epoch": 2, "pop_size": 6},
    warmup_epochs=3,
    size_hidden=7,
    min_hidden=2,
    max_hidden=4,
)


@pytest.mark.parametrize("kind", ["WeightedLinear", "Product", "Summation", "Expansion", "Shortcut"])
def test_compact_network_is_selected_subnetwork(kind):
    y = X[:, :2]
    reg = PrunedWnnRegressor(wnn_type=f"CustomWavelet{kind}Network", **OPTS).fit(X, y)
    assert 2 <= reg.best_size_hidden_ <= 4
    assert reg.network_.hidden_dim == len(reg.selected_neurons_) == reg.best_size_hidden_
    assert reg.network_.get_weights_size() < reg.original_parameter_count_
    assert len(reg.warmup_history_) == 3 and len(reg.loss_train_) == 2

    train, valid, yt, yv = train_test_split(X, y, test_size=0.2, random_state=0)
    full = reg._new_network()
    opt = torch.optim.Adam(full.parameters())
    for _ in range(3):
        opt.zero_grad()
        torch.nn.functional.mse_loss(full(torch.tensor(train)), torch.tensor(yt)).backward()
        opt.step()
    with torch.no_grad():
        dropped = np.setdiff1d(np.arange(7), reg.selected_neurons_)
        full.output_layer.weight.view(2, 7, -1)[:, dropped, :] = 0
        small = deepcopy(reg.network_)
        small.set_weights(reg.initial_weights_)
        expected = full(torch.tensor(valid))
        torch.testing.assert_close(small(torch.tensor(valid)), expected)
        loss = np.mean((expected.numpy() - yv) ** 2)
    assert reg.best_fitness_ == pytest.approx(loss + reg.complexity_penalty * reg.best_size_hidden_ / 7)
    assert not np.array_equal(reg.network_.get_weights(), reg.initial_weights_)


@pytest.mark.parametrize("n", [2, 3])
def test_pruned_classification(n):
    labels = np.array(["cat", "dog", "bird"])[np.arange(60) % n]
    clf = PrunedWnnClassifier(**OPTS, mode="thread", n_workers=2, valid_rate=None)
    pipe = make_pipeline(DataTransformer(), clf).fit(X, labels)
    assert pipe.predict_proba(X).shape == (60, n)
    again = clone(pipe).fit(X, labels)
    np.testing.assert_array_equal(pipe.predict_proba(X), again.predict_proba(X))
    np.testing.assert_array_equal(clf.selected_neurons_, again[-1].selected_neurons_)


@pytest.mark.parametrize(
    "kwargs",
    [{"min_hidden": 5}, {"max_hidden": 8}, {"warmup_epochs": 0}, {"wnn_type": "CustomWaveletDeepNetwork"}],
)
def test_pruning_constraints(kwargs):
    with pytest.raises(ValueError):
        PrunedWnnRegressor(**{**OPTS, **kwargs}).fit(X, X[:, 0])
