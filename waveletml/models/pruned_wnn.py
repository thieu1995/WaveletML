"""Structured pruning of pretrained single-hidden-layer wavelet networks."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from mealpy import FloatVar

from waveletml.models import custom_wnn as networks
from waveletml.models.base_model import WnnClassifierMixin, WnnRegressorMixin
from waveletml.models.gd_wnn import BaseGdWnnModel
from waveletml.models.hybrid_wnn import _EvolutionMixin


def _selected(vector, minimum, maximum):
    """Threshold continuous scores and enforce the width budget by rank."""
    count = int(np.clip(np.count_nonzero(vector > 0), minimum, maximum))
    return np.sort(np.argsort(-vector, kind="stable")[:count])


@dataclass
class _PruningLoss:
    features: torch.Tensor
    linear: torch.nn.Linear
    shortcut: torch.Tensor
    activation: torch.nn.Module
    target: torch.Tensor
    criterion: torch.nn.Module
    minimum: int
    maximum: int
    penalty: float

    @torch.no_grad()
    def __call__(self, vector):
        indices = _selected(vector, self.minimum, self.maximum)
        mask = self.features.new_zeros(len(vector))
        mask[indices] = 1
        # Expansion stores one contiguous block of input_dim columns per unit.
        grouped = self.features.reshape(len(self.features), len(vector), -1)
        features = (grouped * mask[None, :, None]).flatten(1)
        prediction = self.activation(self.linear(features) + self.shortcut)
        return self.criterion(prediction, self.target).item() + self.penalty * len(indices) / len(vector)


def _transfer(source, target, indices):
    """Copy the selected wavelets and matching readout columns, preserving bias and skip weights."""
    state = source.state_dict()
    for name in source.wavelet_layer.state_dict():
        key = "wavelet_layer." + name
        state[key] = state[key][indices]
    weight = state["output_layer.weight"]
    grouped = weight.reshape(weight.shape[0], source.hidden_dim, -1)
    state["output_layer.weight"] = grouped[:, indices, :].flatten(1)
    target.load_state_dict(state)


class BasePrunedWnn(_EvolutionMixin, BaseGdWnnModel):
    """Train a wide wavelet network, select a subset of neurons and fine-tune.

    The warm-up uses full batches on CPU. MEALPY minimizes masked loss plus
    complexity_penalty times the retained fraction. The retained network
    uses a fresh PyTorch optimizer and the usual mini-batch callback loop.
    """

    def __init__(
        self,
        size_hidden=20,
        wavelet_fn="morlet",
        act_output=None,
        epochs=100,
        batch_size=16,
        optim="Adam",
        optim_params=None,
        valid_rate=0.2,
        seed=42,
        verbose=True,
        device=None,
        wnn_type=None,
        callbacks=None,
        *,
        mha_optim="OriginalDE",
        mha_params=None,
        mode="single",
        n_workers=None,
        termination=None,
        warmup_epochs=10,
        min_hidden=1,
        max_hidden=None,
        complexity_penalty=0.01,
    ):
        super().__init__(
            size_hidden,
            wavelet_fn,
            act_output,
            epochs,
            batch_size,
            optim,
            optim_params,
            valid_rate,
            seed,
            verbose,
            device,
            wnn_type,
            callbacks,
        )
        self.mha_optim = mha_optim
        self.mha_params = mha_params
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.warmup_epochs = warmup_epochs
        self.min_hidden = min_hidden
        self.max_hidden = max_hidden
        self.complexity_penalty = complexity_penalty

    def _warmup(self, net, train):
        X, y = (t.cpu() for t in train)
        optimizer = getattr(torch.optim, self.optim)(net.parameters(), **(self.optim_params or {}))
        self.warmup_history_ = []
        net.train()
        for _ in range(self.warmup_epochs):
            optimizer.zero_grad()
            loss = self.criterion_(net(X), y)
            loss.backward()
            optimizer.step()
            self.warmup_history_.append(loss.item())
        net.eval()

    def _initialize_network(self, train, validation):
        maximum = self.size_hidden if self.max_hidden is None else self.max_hidden
        if not all(isinstance(n, Integral) for n in (self.min_hidden, maximum, self.size_hidden)) or not (
            1 <= self.min_hidden <= maximum <= self.size_hidden
        ):
            raise ValueError("Require 1 <= min_hidden <= max_hidden <= size_hidden with integer widths.")
        if not isinstance(self.warmup_epochs, Integral) or self.warmup_epochs < 1:
            raise ValueError("warmup_epochs must be a positive integer.")
        if not np.isfinite(self.complexity_penalty) or self.complexity_penalty < 0:
            raise ValueError("complexity_penalty must be finite and nonnegative.")
        net = self._new_network()
        if type(net) not in (
            networks.CustomWaveletWeightedLinearNetwork,
            networks.CustomWaveletExpansionNetwork,
            networks.CustomWaveletSummationNetwork,
            networks.CustomWaveletProductNetwork,
            networks.CustomWaveletShortcutNetwork,
        ):
            raise ValueError("Pruning supports built-in single-hidden-layer networks only.")
        self._warmup(net, train)
        self.original_parameter_count_ = net.get_weights_size()
        X, y = (t.cpu() for t in (validation if validation is not None else train))
        with torch.no_grad():
            shortcut = net.shortcut(X) if hasattr(net, "shortcut") else X.new_zeros(1)
            objective = _PruningLoss(
                net.wavelet_layer(X),
                net.output_layer,
                shortcut,
                net.act_out,
                y,
                self.criterion_,
                self.min_hidden,
                maximum,
                self.complexity_penalty,
            )
        limits = np.ones(self.size_hidden)
        winner = self._evolve(FloatVar(lb=-limits, ub=limits), objective)
        self.selected_neurons_ = _selected(winner, self.min_hidden, maximum)
        self.best_size_hidden_ = len(self.selected_neurons_)
        compact = self._new_network(hidden_dim=self.best_size_hidden_)
        _transfer(net, compact, self.selected_neurons_)
        self.initial_weights_ = compact.get_weights()
        return compact


class PrunedWnnClassifier(WnnClassifierMixin, BasePrunedWnn):
    """Classifier with evolutionary hidden-unit pruning between gradient phases."""


class PrunedWnnRegressor(WnnRegressorMixin, BasePrunedWnn):
    """Regressor with evolutionary hidden-unit pruning between gradient phases."""
