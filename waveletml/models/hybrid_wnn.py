"""Hybrid wavelet training with MEALPY and PyTorch."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from mealpy import FloatVar

from waveletml.models.base_model import WnnClassifierMixin, WnnRegressorMixin
from waveletml.models.gd_wnn import BaseGdWnnModel
from waveletml.models.mha_wnn import BaseMhaWnnModel, make_optimizer


@dataclass
class _InitialLoss:
    network: torch.nn.Module
    train: tuple
    criterion: torch.nn.Module
    parallel: bool

    @torch.no_grad()
    def __call__(self, vector):
        net = deepcopy(self.network) if self.parallel else self.network
        net.set_weights(vector)
        X, y = self.train
        return self.criterion(net(X), y).item()


class _EvolutionMixin:
    def _evolve(self, bounds, objective):
        options = {"epoch": 5, "pop_size": 10} if self.mha_params is None else self.mha_params
        optimizer = make_optimizer(self.mha_optim, options)
        problem = {
            "bounds": bounds,
            "obj_func": objective,
            "minmax": "min",
            "log_to": "console" if self.verbose else None,
        }
        winner = optimizer.solve(
            problem,
            seed=self.seed,
            termination=deepcopy(self.termination),
            mode=self.mode,
            n_workers=self.n_workers,
        )
        self.search_history_ = np.asarray(optimizer.history.list_global_best_fit)
        self.search_mode_ = optimizer.mode
        self.best_fitness_ = float(winner.target.fitness)
        if not np.isfinite(self.best_fitness_):
            raise ValueError("No finite solution. Check input scaling and search bounds.")
        # The MEALPY problem owns the training tensors. Retain only the result.
        return winner.solution.copy()


class BaseHybridWnn(_EvolutionMixin, BaseGdWnnModel):
    """Evolve an initial parameter vector, then fine-tune by gradient descent.

    Set mha_optim and mha_params for MEALPY, optim and optim_params for
    PyTorch. Bounds apply to initialization only. The two phases use the
    same training rows and loss. Validation is reserved for fine-tuning.
    """

    def __init__(
        self,
        size_hidden=10,
        wavelet_fn="morlet",
        act_output=None,
        epochs=100,
        batch_size=16,
        optim="Adam",
        optim_params=None,
        valid_rate=0.1,
        seed=42,
        verbose=True,
        device=None,
        wnn_type=None,
        callbacks=None,
        *,
        mha_optim="OriginalDE",
        mha_params=None,
        lb=None,
        ub=None,
        mode="single",
        n_workers=None,
        termination=None,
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
        self.lb = lb
        self.ub = ub
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination

    def _initialize_network(self, train, validation):
        net = self._new_network().eval()
        lower, upper = BaseMhaWnnModel._set_lb_ub(self.lb, self.ub, net.get_weights_size())
        objective = _InitialLoss(
            net, tuple(t.cpu() for t in train), self.criterion_, self.mode in ("thread", "process")
        )
        solution = self._evolve(FloatVar(lb=lower, ub=upper), objective)
        net.set_weights(solution)
        self.initial_weights_ = net.get_weights()
        return net


class HybridWnnClassifier(WnnClassifierMixin, BaseHybridWnn):
    """MEALPY initialization and cross-entropy fine-tuning for classification."""


class HybridWnnRegressor(WnnRegressorMixin, BaseHybridWnn):
    """MEALPY initialization and MSE fine-tuning for regression."""
