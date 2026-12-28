"""Joint topology and weight evolution with local gradient learning."""

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from mealpy import FloatVar, IntegerVar

from waveletml.models.base_model import WnnClassifierMixin, WnnRegressorMixin
from waveletml.models.custom_wnn import CustomWaveletDeepNetwork
from waveletml.models.hybrid_wnn import BaseHybridWnn
from waveletml.models.mha_wnn import BaseMhaWnnModel


@dataclass
class _LocalLearning:
    topologies: list
    selector: IntegerVar
    train: tuple
    selection: tuple
    criterion: torch.nn.Module
    steps: int
    lr: float
    penalty: float

    def refine(self, vector):
        index = int(self.selector.decode(vector[:1])[0])
        # Every trial starts at the encoded weights, including in parallel modes.
        net = deepcopy(self.topologies[index])
        n = net.get_weights_size()
        net.set_weights(vector[1 : n + 1])
        X, y = self.train
        net.train()
        with torch.enable_grad():
            for _ in range(self.steps):
                net.zero_grad(set_to_none=True)
                self.criterion(net(X), y).backward()
                with torch.no_grad():
                    for param in net.parameters():
                        if param.grad is not None:
                            param.add_(param.grad, alpha=-self.lr)
        return index, net.eval()

    def __call__(self, vector):
        _, net = self.refine(vector)
        X, y = self.selection
        with torch.no_grad():
            loss = self.criterion(net(X), y).item()
        # Padded coordinates have no effect on the loss or the complexity cost.
        value = loss + self.penalty * net.get_weights_size() / (len(vector) - 1)
        return value if np.isfinite(value) else float("inf")


class BaseMemeticWnn(BaseHybridWnn):
    """Evolve hidden layouts and initial weights together.

    Each entry in size_hidden describes one candidate network. With the
    default deep network, (8,) denotes one hidden layer and (8, 4) two.
    For a single-layer network family, pass integer widths such as [4, 8].
    Local learning uses full-batch SGD for each evaluation. The winner
    is refined again from its encoded weights before final fine-tuning.
    """

    def __init__(
        self,
        size_hidden=((8,), (12, 6), (12, 8, 4)),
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
        wnn_type=CustomWaveletDeepNetwork,
        callbacks=None,
        *,
        mha_optim="OriginalDE",
        mha_params=None,
        lb=None,
        ub=None,
        mode="single",
        n_workers=None,
        termination=None,
        local_steps=2,
        local_lr=0.01,
        complexity_penalty=0.0,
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
            mha_optim=mha_optim,
            mha_params=mha_params,
            lb=lb,
            ub=ub,
            mode=mode,
            n_workers=n_workers,
            termination=termination,
        )
        self.local_steps = local_steps
        self.local_lr = local_lr
        self.complexity_penalty = complexity_penalty

    def _initialize_network(self, train, validation):
        if not isinstance(self.local_steps, Integral) or self.local_steps < 1:
            raise ValueError("local_steps must be a positive integer.")
        if not np.isfinite(self.local_lr) or self.local_lr <= 0:
            raise ValueError("local_lr must be finite and positive.")
        if not np.isfinite(self.complexity_penalty) or self.complexity_penalty < 0:
            raise ValueError("complexity_penalty must be finite and nonnegative.")
        if not isinstance(self.size_hidden, (list, tuple)) or not self.size_hidden:
            raise ValueError("size_hidden must be a non-empty sequence of candidate layouts.")

        nets = []
        for layout in self.size_hidden:
            widths = layout if isinstance(layout, (tuple, list)) else (layout,)
            if not widths or any(not isinstance(n, Integral) or n < 1 for n in widths):
                raise ValueError("Each size_hidden candidate requires positive integer widths.")
            nets.append(self._new_network(hidden_dim=layout))
        self.parameter_counts_ = np.array([net.get_weights_size() for net in nets])
        largest = int(self.parameter_counts_.max())
        lower, upper = BaseMhaWnnModel._set_lb_ub(self.lb, self.ub, largest)
        selector = IntegerVar(lb=0, ub=len(nets) - 1, name="layout")
        bounds = [selector, FloatVar(lb=lower, ub=upper, name="weights")]
        objective = _LocalLearning(
            nets,
            selector,
            tuple(t.cpu() for t in train),
            tuple(t.cpu() for t in (validation if validation is not None else train)),
            self.criterion_,
            self.local_steps,
            self.local_lr,
            self.complexity_penalty,
        )
        winner = self._evolve(bounds, objective)
        self.best_index_, net = objective.refine(winner)
        self.best_size_hidden_ = self.size_hidden[self.best_index_]
        self.evolved_weights_ = winner[1 : 1 + net.get_weights_size()].copy()
        self.initial_weights_ = net.get_weights()
        return net


class MemeticWnnClassifier(WnnClassifierMixin, BaseMemeticWnn):
    """Select topology and weights by cross entropy after local SGD."""


class MemeticWnnRegressor(WnnRegressorMixin, BaseMemeticWnn):
    """Select topology and weights by mean squared error after local SGD."""
