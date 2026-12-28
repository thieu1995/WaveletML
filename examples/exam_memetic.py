"""Evolve depth, width and weights for a noisy nonlinear regression task.

A memetic algorithm combines population search with local learning.
Each candidate encodes a layout and initial parameters. Its fitness
depends on how well it predicts after a few gradient updates.

Background on topology and weight search
Togelius, Gomez and Schmidhuber (2008). https://doi.org/10.1109/CEC.2008.4631241
Background on learning without inherited updates
Castillo et al. https://arxiv.org/abs/cs/0603004
The layout encoding and penalty below are specific to WaveletML.
"""

import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from waveletml import MemeticWnnRegressor


def main():
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, (240, 2))
    # The target combines a periodic response, a smooth trend and observation noise.
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + rng.normal(0, 0.05, len(X))
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    # Reserve 20% of the training rows to compare candidates. Each tuple lists
    # the widths of one candidate, so (6,) means a single layer of six units.
    model = MemeticWnnRegressor(
        size_hidden=((6,), (12,), (10, 4), (12, 6, 3)),
        mha_optim="OriginalDE",
        mha_params={"epoch": 5, "pop_size": 10},
        # Take three full-batch SGD steps per candidate. The population keeps the
        # original vectors, while the score reflects the learned weights.
        local_steps=3,
        local_lr=0.02,
        # Add 0.01 times the fraction of the largest parameter count to validation MSE.
        complexity_penalty=0.01,
        optim="Adam",
        optim_params={"lr": 0.01},
        epochs=40,
        valid_rate=0.2,
        seed=42,
        verbose=False,
    )
    # Replay the winner’s SGD steps and fine-tune its weights with Adam.
    model.fit(X_train, y_train)
    print("Selected hidden layers", model.best_size_hidden_)
    print("Trainable parameters", model.network_.get_weights_size())
    print("Selection objective before Adam", model.best_fitness_)
    # RMSE measures final error in target units, without the size penalty.
    print("Test RMSE", np.sqrt(mean_squared_error(y_test, model.predict(X_test))))


if __name__ == "__main__":
    main()
