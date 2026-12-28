"""Select a wavelet architecture without using the final test partition.

A wavelet network learns where each hidden unit responds. Here Adam
learns the network weights. Differential evolution (DE) searches discrete
choices of architecture, wavelet family and learning rate using CV scores.

DE background
Storn and Price (1997). https://doi.org/10.1023/A:1008202821328
WaveletML maps DE candidates to sklearn parameter grids.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from waveletml import (
    CustomWaveletDeepNetwork,
    CustomWaveletShortcutNetwork,
    DataTransformer,
    GdWnnClassifier,
    MhaWnnSearchCV,
)


def main():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    # Fit scaling inside each fold. Disable the extra random validation split.
    pipeline = Pipeline(
        [
            ("scale", DataTransformer()),
            ("net", GdWnnClassifier(epochs=15, valid_rate=None, seed=42, verbose=False)),
        ]
    )
    # The net__ prefix selects the estimator step. Deep networks stack projections.
    # Shortcut networks combine product wavelets with a direct linear term.
    grids = [
        {"net__wnn_type": [CustomWaveletDeepNetwork], "net__size_hidden": [(12, 6), (8, 8, 4)]},
        {"net__wnn_type": [CustomWaveletShortcutNetwork], "net__size_hidden": [8, 16]},
    ]
    for grid in grids:
        grid["net__wavelet_fn"] = ["morlet", "mexican_hat"]
        grid["net__optim_params"] = [{"lr": 0.01}, {"lr": 0.005}]
    # A small population may visit only part of the grid. Compare candidates
    # by mean per-class recall, then refit the winner on all training rows.
    search = MhaWnnSearchCV(
        pipeline, grids, scoring="balanced_accuracy", cv=3, optim_params={"epoch": 2, "pop_size": 6}, seed=42
    )
    search.fit(X_train, y_train)
    print("Selected parameters", search.best_params_)
    print("Mean validation score", search.best_score_)
    # Use the untouched test partition once for the final estimate.
    print("Held-out score", search.score(X_test, y_test))


if __name__ == "__main__":
    main()
