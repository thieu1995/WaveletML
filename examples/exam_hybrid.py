"""Choose a hybrid WNN topology on training folds, then score once on unseen rows."""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from waveletml import (
    CustomWaveletDeepNetwork,
    CustomWaveletShortcutNetwork,
    DataTransformer,
    HybridWnnClassifier,
    MhaWnnSearchCV,
)


def main():
    X, y = load_iris(return_X_y=True)
    train, test, labels, targets = train_test_split(X, y, stratify=y, random_state=42)
    model = HybridWnnClassifier(
        mha_optim="OriginalPSO",
        mha_params={"epoch": 3, "pop_size": 8},
        optim="Adam",
        optim_params={"lr": 0.02},
        epochs=12,
        valid_rate=None,
        seed=42,
        verbose=False,
    )
    pipe = Pipeline([("scale", DataTransformer()), ("net", model)])
    grids = [
        {"net__wnn_type": [CustomWaveletDeepNetwork], "net__size_hidden": [(8, 4), (12, 6)]},
        {"net__wnn_type": [CustomWaveletShortcutNetwork], "net__size_hidden": [6, 12]},
    ]
    search = MhaWnnSearchCV(
        pipe, grids, cv=3, scoring="balanced_accuracy", optim_params={"epoch": 2, "pop_size": 6}, seed=42
    )
    search.fit(train, labels)
    fitted = search.best_estimator_["net"]
    print("Selected architecture", search.best_params_)
    print("Training loss before Adam", fitted.best_fitness_)
    print("Held-out balanced accuracy", search.score(test, targets))


if __name__ == "__main__":
    main()
