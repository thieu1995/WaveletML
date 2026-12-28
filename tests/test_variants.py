import numpy as np
import pytest
import torch

from waveletml import (
    CustomWaveletDeepNetwork,
    CustomWaveletExpansionNetwork,
    CustomWaveletProductNetwork,
    CustomWaveletShortcutNetwork,
    CustomWaveletSummationNetwork,
    CustomWaveletWeightedLinearNetwork,
    GdWnnRegressor,
    MhaWnnClassifier,
)


@pytest.mark.parametrize(
    "architecture,width,count",
    [
        (CustomWaveletWeightedLinearNetwork, 5, 31),
        (CustomWaveletProductNetwork, 5, 36),
        (CustomWaveletSummationNetwork, 5, 36),
        (CustomWaveletExpansionNetwork, 5, 46),
        (CustomWaveletShortcutNetwork, 5, 39),
        (CustomWaveletDeepNetwork, (5, 4), 58),
    ],
)
def test_documented_search_dimensions(architecture, width, count):
    network = architecture(3, width, 1, seed=0)
    assert sum(p.numel() for p in network.parameters() if p.requires_grad) == count
    assert network.get_weights_size() == network.get_weights().size == count


def test_shortcut_formula():
    net = CustomWaveletShortcutNetwork(3, 5, 1, seed=0)
    assert net.get_weights_size() == 39
    with torch.no_grad():
        net.output_layer.weight.zero_()
        net.output_layer.bias.fill_(1)
        net.shortcut.weight.fill_(2)
    x = torch.arange(12.0).reshape(4, 3)
    torch.testing.assert_close(net(x).ravel(), 1 + 2 * x.sum(dim=1))
    net.set_weights(np.zeros(net.get_weights_size()))
    assert torch.isfinite(net(x)).all()


def test_shortcut_estimators():
    x = np.random.default_rng(42).normal(size=(30, 2))
    params = dict(wnn_type=CustomWaveletShortcutNetwork, verbose=False)
    reg = GdWnnRegressor(epochs=2, **params).fit(x, x[:, 0])
    assert reg.network_.shortcut.weight.grad.abs().sum() > 0
    clf = MhaWnnClassifier(optim_params={"epoch": 1, "pop_size": 5}, **params).fit(x, x[:, 0] > 0)
    assert clf.predict_proba(x).shape == (30, 2)


def test_deep_topology_and_weights():
    x = np.random.default_rng(42).normal(size=(30, 2))
    reg = GdWnnRegressor(wnn_type=CustomWaveletDeepNetwork, size_hidden=(6, 4, 3), epochs=2, verbose=False)
    reg.fit(x, x)
    net = reg.network_
    assert [layer.weights.shape for layer in net.hidden_layers] == [(6, 2), (4, 6), (3, 4)]
    assert all(layer.scales.grad.abs().sum() > 0 for layer in net.hidden_layers)
    replica = CustomWaveletDeepNetwork(2, (6, 4, 3), 2).double()
    replica.set_weights(net.get_weights())
    np.testing.assert_allclose(replica(torch.tensor(x)).detach().numpy(), reg.predict(x))
    clf = MhaWnnClassifier(
        wnn_type="CustomWaveletDeepNetwork",
        size_hidden=3,
        optim_params={"epoch": 1, "pop_size": 5},
        verbose=False,
    ).fit(x, x[:, 0] > 0)
    assert len(clf.network_.hidden_layers) == 2


def test_registered_functions_and_activations():
    for name in CustomWaveletDeepNetwork.SUPPORTED_WAVELETS:
        net = CustomWaveletDeepNetwork(3, 5, 2, wavelet_fn=name, seed=0)
        assert torch.isfinite(net(torch.ones(4, 3))).all()
    for name in CustomWaveletDeepNetwork.SUPPORTED_ACTIVATIONS:
        net = CustomWaveletDeepNetwork(3, 5, 2, act_output=name, seed=0)
        assert net(torch.ones(4, 3)).shape == (4, 2)
