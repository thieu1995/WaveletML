"""Optimize the trainable parameters of a wavelet network using MEALPY."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from mealpy import Optimizer, get_all_optimizers, FloatVar
from permetrics import ClassificationMetric, RegressionMetric

from waveletml.helpers.evaluator import (
    get_all_regression_metrics,
    get_all_classification_metrics,
    PROBABILITY_METRICS,
    metric_value,
)
from waveletml.models.base_model import BaseModel, WnnClassifierMixin, WnnRegressorMixin, probabilities


def make_optimizer(optim, params):
    """Create an independent optimizer for every fit."""
    if isinstance(optim, Optimizer):
        instance = deepcopy(optim)
        options = dict(params or {})
        instance.name = options.pop("name", instance.name)
        if options:
            instance.set_parameters(options)
        return instance
    cls = get_all_optimizers(verbose=False).get(optim)
    if cls is None:
        raise ValueError(f"Unknown MEALPY optimizer {optim!r}.")
    return cls(**({"epoch": 300, "pop_size": 30} if params is None else params))


@dataclass
class _Fitness:
    network: torch.nn.Module
    X: torch.Tensor
    y: np.ndarray
    classification: bool
    metric: str
    parallel: bool

    @torch.no_grad()
    def __call__(self, solution):
        # Worker threads and multiprocessing tensor storage can share parameters.
        net = deepcopy(self.network) if self.parallel else self.network
        net.set_weights(solution)
        output = net(self.X)
        if self.classification:
            proba = probabilities(output).numpy()
            pred = proba if self.metric in PROBABILITY_METRICS else proba.argmax(axis=1)
            evaluator = ClassificationMetric(self.y, pred)
        else:
            evaluator = RegressionMetric(self.y, output.numpy())
        return float(np.mean(metric_value(evaluator, self.metric)))


class BaseMhaWnnModel(BaseModel):
    """Fit weights, translations and dilations against a training metric.

    The default objective is AS for classification or MSE for regression.
    Bounds can be scalars or vectors matching the trainable parameter count.
    MEALPY modes are single, swarm, thread and process. Inspect optimizer.mode
    after fit for algorithms that fall back to sequential execution.
    """

    SUPPORTED_OPTIMIZERS = list(get_all_optimizers(verbose=False))
    SUPPORTED_CLS_OBJECTIVES = get_all_classification_metrics()
    SUPPORTED_REG_OBJECTIVES = get_all_regression_metrics()

    def __init__(
        self,
        size_hidden=10,
        wavelet_fn="morlet",
        act_output=None,
        optim="OriginalDE",
        optim_params=None,
        obj_name=None,
        seed=42,
        verbose=True,
        wnn_type=None,
        lb=None,
        ub=None,
        mode="single",
        n_workers=None,
        termination=None,
    ):
        self.size_hidden = size_hidden
        self.wavelet_fn = wavelet_fn
        self.act_output = act_output
        self.optim = optim
        self.optim_params = optim_params
        self.obj_name = obj_name
        self.seed = seed
        self.verbose = verbose
        self.wnn_type = wnn_type
        self.lb = lb
        self.ub = ub
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination

    @property
    def minmax(self):
        return self.minmax_

    def get_name(self):
        return f"{self.optimizer_.name}-WNN-{self.optim_params}"

    def build_model(self):
        self.network_ = self._new_network().eval()
        self.optimizer_ = make_optimizer(self.optim, self.optim_params)

    @staticmethod
    def _set_lb_ub(lb=None, ub=None, n_dims=None):
        lower = np.broadcast_to(np.asarray(-1 if lb is None else lb, dtype=float).ravel(), (n_dims,))
        upper = np.broadcast_to(np.asarray(1 if ub is None else ub, dtype=float).ravel(), (n_dims,))
        if not (np.isfinite(lower).all() and np.isfinite(upper).all() and (lower < upper).all()):
            raise ValueError("Bounds must be finite with lb < ub for every weight.")
        return lower.copy(), upper.copy()

    def objective_function(self, solution):
        """Evaluate a vector using the fitted training objective."""
        return self.optimizer_.problem.obj_func(solution)

    def fit(self, X, y):
        """Optimize the selected training objective and restore the best candidate."""
        X, y = self._prepare(X, y)
        metrics = self.SUPPORTED_CLS_OBJECTIVES if self._classification else self.SUPPORTED_REG_OBJECTIVES
        self.obj_name_ = self._defaults[0] if self.obj_name is None else self.obj_name
        if self.obj_name_ not in metrics:
            raise ValueError(
                "obj_name is not supported. Please check the library: permetrics to see the supported objective function."
            )
        self.minmax_ = metrics[self.obj_name_]
        self.build_model()
        lb, ub = self._set_lb_ub(self.lb, self.ub, self.network_.get_weights_size())
        fitness = _Fitness(
            deepcopy(self.network_),
            torch.tensor(X),
            y,
            self._classification,
            self.obj_name_,
            self.mode in ("thread", "process"),
        )
        problem = {
            "obj_func": fitness,
            "bounds": FloatVar(lb=lb, ub=ub),
            "minmax": self.minmax_,
            "log_to": "console" if self.verbose else None,
        }
        best = self.optimizer_.solve(
            problem,
            mode=self.mode,
            n_workers=self.n_workers,
            termination=deepcopy(self.termination),
            seed=self.seed,
        )
        self.network_.set_weights(best.solution)
        self.loss_train_ = np.asarray(self.optimizer_.history.list_global_best_fit)
        self._fitted = True
        return self


class MhaWnnClassifier(WnnClassifierMixin, BaseMhaWnnModel):
    """MEALPY classifier with label and probability objectives."""


class MhaWnnRegressor(WnnRegressorMixin, BaseMhaWnnModel):
    """MEALPY regressor averaging the objective across target columns."""
