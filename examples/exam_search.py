"""Select a wavelet architecture without using the final test partition."""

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
    pipeline = Pipeline(
        [
            ("scale", DataTransformer()),
            ("net", GdWnnClassifier(epochs=15, valid_rate=None, seed=42, verbose=False)),
        ]
    )
    grids = [
        {"net__wnn_type": [CustomWaveletDeepNetwork], "net__size_hidden": [(12, 6), (8, 8, 4)]},
        {"net__wnn_type": [CustomWaveletShortcutNetwork], "net__size_hidden": [8, 16]},
    ]
    for grid in grids:
        grid["net__wavelet_fn"] = ["morlet", "mexican_hat"]
        grid["net__optim_params"] = [{"lr": 0.01}, {"lr": 0.005}]
    search = MhaWnnSearchCV(
        pipeline, grids, scoring="balanced_accuracy", cv=3, optim_params={"epoch": 2, "pop_size": 6}, seed=42
    )
    search.fit(X_train, y_train)
    print("Selected parameters", search.best_params_)
    print("Mean validation score", search.best_score_)
    print("Held-out score", search.score(X_test, y_test))


if __name__ == "__main__":
    main()
