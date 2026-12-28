#!/usr/bin/env python
# Created by "Thieu" at 22:46, 24/05/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Classify two breast cancer dataset labels with sums of wavelets.

Each hidden unit adds one wavelet response per feature. A feature outside
its wavelet window contributes little while the other features still contribute.
This additive aggregation is a WaveletML design choice.
MEALPY searches the complete parameter vector using a genetic algorithm.

Wavelet network background
Zhang and Benveniste (1992), Wavelet networks. https://doi.org/10.1109/72.165591
Optimizer implementation
Nguyen and Mirjalili (2023), MEALPY. https://doi.org/10.1016/j.sysarc.2023.102871
"""

from sklearn.datasets import load_breast_cancer
from waveletml import Data, MhaWnnClassifier, CustomWaveletSummationNetwork

# The dataset ships with sklearn. Each row represents one observation.
X, y = load_breast_cancer(return_X_y=True)
data = Data(X, y)

# Set aside test rows before fitting any transform or selecting parameters.
data.split_train_test(test_size=0.2, random_state=2, inplace=True, shuffle=True, stratify=y)
print(data.X_train.shape, data.X_test.shape)

# Fit the two scaling steps on training data and reuse them on the test rows.
data.X_train, scaler_X = data.scale(data.X_train, scaling_methods=("standard", "minmax"))
data.X_test = scaler_X.transform(data.X_test)

# Encoding is optional. Keeping the encoder lets us map predictions back to labels.
data.y_train, scaler_y = data.encode_label(data.y_train)
data.y_test = scaler_y.transform(data.y_test)

# BaseGA evolves a population of candidate weights to maximize training accuracy.
# epoch counts generations and pop_size sets the number of candidates.
model = MhaWnnClassifier(
    size_hidden=10,
    wavelet_fn="morlet",
    act_output=None,
    optim="BaseGA",
    optim_params={"epoch": 50, "pop_size": 30, "name": "GA"},
    obj_name="AS",
    seed=42,
    verbose=False,
    wnn_type=CustomWaveletSummationNetwork,
    lb=None,
    ub=None,
    mode="single",
    n_workers=None,
    termination=None,
)
# Fit centers, scales and readout weights on the training partition.
model.fit(X=data.X_train, y=data.y_train)

# Evaluate once on the held-out partition.
y_pred = model.predict(data.X_test)
print("First five predictions", y_pred[:5])
# Probability column j corresponds to model.classes_[j].
print(model.predict_proba(data.X_test[:5]))

# PS and RS measure precision and recall. F1S balances the two.
print(
    model.evaluate(
        y_true=data.y_test, y_pred=y_pred, list_metrics=["F2S", "CKS", "FBS", "PS", "RS", "NPV", "F1S"]
    )
)

for k, v in model.network.named_parameters():
    print(k, tuple(v.shape))
