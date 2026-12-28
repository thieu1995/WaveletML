import numpy as np
import torch

from waveletml import CustomWaveletShortcutNetwork, GdWnnRegressor, MhaWnnClassifier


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
