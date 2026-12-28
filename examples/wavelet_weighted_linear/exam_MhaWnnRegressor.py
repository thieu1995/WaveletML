#!/usr/bin/env python
# Created by "Thieu" at 22:43, 24/05/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Predict diabetes progression with a weighted projection.

Each neuron mixes the features with learned weights before evaluating a
localized Morlet response. Its center and scale determine which range of
the projection activates it. This is the default WaveletML architecture.
MEALPY searches the complete parameter vector using a genetic algorithm.

Wavelet network background
Zhang and Benveniste (1992), Wavelet networks. https://doi.org/10.1109/72.165591
Optimizer implementation
Nguyen and Mirjalili (2023), MEALPY. https://doi.org/10.1016/j.sysarc.2023.102871
"""

from sklearn.datasets import load_diabetes
from waveletml import Data, MhaWnnRegressor

# The dataset ships with sklearn. Each row represents one observation.
X, y = load_diabetes(return_X_y=True)
data = Data(X, y)

# Set aside test rows before fitting any transform or selecting parameters.
data.split_train_test(test_size=0.2, random_state=2, inplace=True)
print(data.X_train.shape, data.X_test.shape)

# Fit the two scaling steps on training data and reuse them on the test rows.
data.X_train, scaler_X = data.scale(data.X_train, scaling_methods=("standard", "minmax"))
data.X_test = scaler_X.transform(data.X_test)

# Scale targets for fitting, then report errors in the original target units.
data.y_train, scaler_y = data.scale(data.y_train, scaling_methods=("standard", "minmax"))

# BaseGA evolves a population of candidate weights to minimize training mean squared error.
# epoch counts generations and pop_size sets the number of candidates.
model = MhaWnnRegressor(
    size_hidden=10,
    wavelet_fn="morlet",
    act_output=None,
    optim="BaseGA",
    optim_params={"epoch": 40, "pop_size": 20},
    obj_name="MSE",
    seed=42,
    verbose=False,
    wnn_type=None,
    lb=None,
    ub=None,
    mode="single",
    n_workers=None,
    termination=None,
)
# Fit centers, scales and readout weights on the training partition.
model.fit(data.X_train, data.y_train)

# Evaluate once on the held-out partition.
y_pred = scaler_y.inverse_transform(model.predict(data.X_test)).ravel()
print("First five predictions", y_pred[:5])

# R2 compares with the mean predictor. MAE and RMSE use the original units.
print(model.evaluate(y_true=data.y_test, y_pred=y_pred, list_metrics=["R2", "MAE", "RMSE"]))

for k, v in model.network.named_parameters():
    print(k, tuple(v.shape))
