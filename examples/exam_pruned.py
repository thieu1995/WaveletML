"""Prune a wavelet expansion classifier under an explicit width budget.

Pruning removes complete wavelet units. In an expansion network, each
unit contributes one readout column per input feature. Removing a unit
therefore removes a whole block of columns as well as centers and scales.

Yang and Chen (2012) studied evolutionary construction and pruning.
https://doi.org/10.1016/j.neucom.2012.01.024
WaveletML uses a bounded mask search between two gradient phases.
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from waveletml import CustomWaveletExpansionNetwork, DataTransformer, PrunedWnnClassifier


def main():
    X, y = load_breast_cancer(return_X_y=True)
    train, test, yt, yv = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    # Start with 20 units. Retain the best subset found within the 4–10 unit budget.
    model = PrunedWnnClassifier(
        wnn_type=CustomWaveletExpansionNetwork,
        size_hidden=20,
        min_hidden=4,
        max_hidden=10,
        # Fit the wide model for ten full-batch steps before scoring any mask.
        warmup_epochs=10,
        # Score masks by validation cross entropy plus 0.02 times the retained fraction.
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
    # The scaler sees only outer training rows. The model then makes an internal
    # validation split for mask selection and fine-tunes the smaller network.
    pipe.fit(train, yt)
    # Indices refer to the original network. The final parameter count includes
    # only retained units and their readout weights plus the bias.
    print("Retained units", model.selected_neurons_)
    print(
        "Parameters before and after pruning",
        model.original_parameter_count_,
        model.network_.get_weights_size(),
    )
    print("Held-out accuracy", pipe.score(test, yv))


if __name__ == "__main__":
    main()
