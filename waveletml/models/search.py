"""Cross-validated evolutionary model selection."""

from copy import deepcopy

import numpy as np
from mealpy import IntegerVar
from sklearn.model_selection import GridSearchCV, ParameterGrid

from waveletml.models.mha_wnn import make_optimizer


class MhaWnnSearchCV(GridSearchCV):
    """Select a finite set of estimator parameters using a MEALPY optimizer.

    Pass a dictionary of candidate sequences or a list of conditional grids.
    One integer per parameter selects a value in a single grid. Conditional
    grids use one index into the combined ParameterGrid. Repeated indices use
    the cached fold average. Use a single sklearn scorer (higher is better)
    and a deterministic CV splitter. The search seed controls MEALPY only.

    The optimizer proposes candidates sequentially. Set n_jobs to parallelize
    folds. As in GridSearchCV, ``best_estimator_`` is refitted on all supplied
    rows by default. ``cv_results_`` contains the candidates actually evaluated.
    """

    def __init__(
        self,
        estimator,
        param_grid,
        *,
        optim="OriginalDE",
        optim_params=None,
        scoring=None,
        cv=5,
        n_jobs=None,
        refit=True,
        seed=42,
        verbose=0,
        termination=None
    ):
        super().__init__(
            estimator,
            param_grid,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            refit=refit,
            verbose=verbose,
            error_score="raise",
        )
        self.optim = optim
        self.optim_params = optim_params
        self.seed = seed
        self.termination = termination

    def _run_search(self, evaluate_candidates, *, callback_ctx=None):
        grid = ParameterGrid(self.param_grid)
        if not len(grid):
            raise ValueError("Provide at least one candidate.")
        if isinstance(self.scoring, (list, tuple, dict, set)):
            raise ValueError("Choose a single scorer for MEALPY.")
        names = sorted(self.param_grid) if isinstance(self.param_grid, dict) else []
        sizes = [len(self.param_grid[name]) for name in names] or [len(grid)]
        bounds = IntegerVar(lb=[0] * len(sizes), ub=[size - 1 for size in sizes])
        cache = {}

        def objective(solution):
            indices = tuple(map(int, bounds.decode(solution)))
            if indices not in cache:
                if names:
                    params = {name: self.param_grid[name][i] for name, i in zip(names, indices)}
                else:
                    params = grid[indices[0]]
                result = evaluate_candidates([params])
                score = float(result["mean_test_score"][-1])
                if not np.isfinite(score):
                    raise ValueError("Search requires finite cross-validation scores.")
                cache[indices] = score
            return cache[indices]

        options = self.optim_params if self.optim_params is not None else {"epoch": 5, "pop_size": 10}
        optimizer = make_optimizer(self.optim, options)
        problem = {
            "bounds": bounds,
            "minmax": "max",
            "obj_func": objective,
            "log_to": "console" if self.verbose else None,
        }
        optimizer.solve(problem, mode="single", seed=self.seed, termination=deepcopy(self.termination))
        # Do not keep the local objective closure or the CV training data.
        self.search_history_ = np.asarray(optimizer.history.list_global_best_fit)
