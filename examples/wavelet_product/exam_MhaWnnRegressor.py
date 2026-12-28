#!/usr/bin/env python
# Created by "Thieu" at 22:54, 24/05/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Predict diabetes progression with products of wavelets.

Each neuron multiplies one localized response per feature. A single
small response can suppress the whole product. Check the effect of scaling,
especially with many features. This example uses the product term alone.
MEALPY searches the complete parameter vector using a genetic algorithm.

Wavelet network background
Alexandridis, Kampouridis and Cramer (2017), section 3.3.1. https://doi.org/10.1016/j.ijforecast.2016.07.002
Optimizer implementation
Nguyen and Mirjalili (2023), MEALPY. https://doi.org/10.1016/j.sysarc.2023.102871
"""

from sklearn.datasets import load_diabetes
from waveletml import Data, MhaWnnRegressor, CustomWaveletProductNetwork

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
    wnn_type=CustomWaveletProductNetwork,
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
