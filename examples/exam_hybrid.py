"""Choose a hybrid WNN topology on training folds, then score once on unseen rows.

A wavelet neuron responds near a learned center. A poor starting center
can give tiny gradients. Particle swarm optimization (PSO) first tries
whole networks, then Adam refines the winner. The outer search compares
two network families on Iris. The small budgets keep the demo quick.

Huang et al. (2018) initialized a fuzzy wavelet model with a genetic algorithm.
This example adapts their global-to-local strategy to ordinary WNNs and PSO.
https://doi.org/10.1155/2018/8241342
"""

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
    # Inside each fold, PSO minimizes training cross entropy for three generations.
    # Adam starts at the winning vector. The fold itself supplies the validation data.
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
    # A tuple lists successive deep layers. A shortcut adds a linear path to
    # the product wavelets and takes one integer width.
    grids = [
        {"net__wnn_type": [CustomWaveletDeepNetwork], "net__size_hidden": [(8, 4), (12, 6)]},
        {"net__wnn_type": [CustomWaveletShortcutNetwork], "net__size_hidden": [6, 12]},
    ]
    # The outer differential evolution search maximizes average class recall.
    # Its budget is separate from the PSO budget inside each fit.
    search = MhaWnnSearchCV(
        pipe, grids, cv=3, scoring="balanced_accuracy", optim_params={"epoch": 2, "pop_size": 6}, seed=42
    )
    search.fit(train, labels)
    # The best pipeline is refitted on all training rows. best_fitness_ is its
    # pre-Adam training loss, on a different scale from balanced accuracy.
    fitted = search.best_estimator_["net"]
    print("Selected architecture", search.best_params_)
    print("Training loss before Adam", fitted.best_fitness_)
    print("Held-out balanced accuracy", search.score(test, targets))


if __name__ == "__main__":
    main()
