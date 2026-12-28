"""Prune a wavelet expansion classifier under an explicit width budget."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from waveletml import CustomWaveletExpansionNetwork, DataTransformer, PrunedWnnClassifier


def main():
    X, y = load_breast_cancer(return_X_y=True)
    train, test, yt, yv = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    model = PrunedWnnClassifier(
        wnn_type=CustomWaveletExpansionNetwork,
        size_hidden=20,
        min_hidden=4,
        max_hidden=10,
        warmup_epochs=10,
        complexity_penalty=0.02,
        mha_optim="OriginalDE",
        mha_params={"epoch": 5, "pop_size": 10},
        optim="Adam",
        optim_params={"lr": 0.005},
        epochs=15,
        valid_rate=0.2,
        seed=42,
        verbose=False,
    )
    pipe = make_pipeline(DataTransformer(), model)
    pipe.fit(train, yt)
    print("Retained units", model.selected_neurons_)
    print(
        "Parameters before and after pruning",
        model.original_parameter_count_,
        model.network_.get_weights_size(),
    )
    print("Held-out accuracy", pipe.score(test, yv))


if __name__ == "__main__":
    main()
