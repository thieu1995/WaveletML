"""Compare the hybrid regressors on a fixed nonlinear test split across five training seeds."""

from time import perf_counter

import numpy as np
from sklearn.model_selection import train_test_split

from waveletml import GdWnnRegressor, HybridWnnRegressor, MemeticWnnRegressor, PrunedWnnRegressor


def make_models(seed):
    training = dict(epochs=40, valid_rate=0.2, optim_params={"lr": 0.01}, verbose=False, seed=seed)
    hybrid = dict(**training, mha_params={"epoch": 5, "pop_size": 10})
    return (
        GdWnnRegressor(size_hidden=12, **training),
        HybridWnnRegressor(size_hidden=12, **hybrid),
        MemeticWnnRegressor(
            size_hidden=((6,), (12,), (10, 4), (12, 6, 3)),
            local_steps=3,
            local_lr=0.02,
            complexity_penalty=0.01,
            **hybrid,
        ),
        PrunedWnnRegressor(size_hidden=12, min_hidden=3, max_hidden=9, **hybrid),
    )


def main():
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, (240, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + rng.normal(0, 0.05, len(X))
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    results = {}
    print("model,seed,test_rmse,parameters,fit_seconds")
    for seed in range(5):
        for model in make_models(seed):
            start = perf_counter()
            model.fit(X_train, y_train)
            elapsed = perf_counter() - start
            rmse = np.sqrt(np.mean((model.predict(X_test) - y_test) ** 2))
            name = type(model).__name__
            results.setdefault(name, []).append(rmse)
            print(f"{name},{seed},{rmse:.6f},{model.network_.get_weights_size()},{elapsed:.3f}")

    print("\nTest RMSE, mean and sample standard deviation over five seeds")
    for name, scores in results.items():
        print(f"{name:24s} {np.mean(scores):.4f} ± {np.std(scores, ddof=1):.4f}")


if __name__ == "__main__":
    main()
