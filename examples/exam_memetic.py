"""Evolve depth, width and weights for a noisy nonlinear regression task."""

import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from waveletml import MemeticWnnRegressor


def main():
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, (240, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + rng.normal(0, 0.05, len(X))
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    model = MemeticWnnRegressor(
        size_hidden=((6,), (12,), (10, 4), (12, 6, 3)),
        mha_optim="OriginalDE",
        mha_params={"epoch": 5, "pop_size": 10},
        local_steps=3,
        local_lr=0.02,
        complexity_penalty=0.01,
        optim="Adam",
        optim_params={"lr": 0.01},
        epochs=40,
        valid_rate=0.2,
        seed=42,
        verbose=False,
    )
    model.fit(X_train, y_train)
    print("Selected hidden layers", model.best_size_hidden_)
    print("Trainable parameters", model.network_.get_weights_size())
    print("Selection objective before Adam", model.best_fitness_)
    print("Test RMSE", np.sqrt(mean_squared_error(y_test, model.predict(X_test))))


if __name__ == "__main__":
    main()
