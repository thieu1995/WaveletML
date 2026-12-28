"""Run the longer sklearn conformance suite with explicit CPU training budgets."""

from sklearn.utils.estimator_checks import check_estimator
from waveletml import (
    DataTransformer,
    GdWnnClassifier,
    GdWnnRegressor,
    MhaWnnClassifier,
    MhaWnnRegressor,
    CustomWaveletShortcutNetwork,
)


def main():
    gd = dict(epochs=50, optim_params={"lr": 0.03}, valid_rate=None, seed=42, verbose=False)
    mha = dict(
        optim="OriginalPSO",
        wnn_type=CustomWaveletShortcutNetwork,
        size_hidden=4,
        optim_params={"epoch": 60, "pop_size": 20},
        seed=42,
        verbose=False,
    )
    for estimator in (
        DataTransformer(),
        GdWnnClassifier(**gd),
        GdWnnRegressor(**gd),
        MhaWnnClassifier(**mha),
        MhaWnnRegressor(**mha),
    ):
        print(f"Checking {type(estimator).__name__}", flush=True)
        check_estimator(estimator)


if __name__ == "__main__":
    main()
