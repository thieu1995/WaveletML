#!/usr/bin/env python
# Created by "Thieu" at 15:49, 23/05/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Classify two breast cancer dataset labels with a weighted projection.

Each neuron mixes the features with learned weights before evaluating a
localized Morlet response. Its center and scale determine which range of
the projection activates it. This is the default WaveletML architecture.
Adam updates the weights, wavelet centers and scales by backpropagation.
This script writes best_model.pt and training_log.txt in the working directory.

Wavelet network background
Zhang and Benveniste (1992), Wavelet networks. https://doi.org/10.1109/72.165591
"""

import torch
from sklearn.datasets import load_breast_cancer
from waveletml import (
    Data,
    GdWnnClassifier,
    EarlyStoppingCallback,
    ModelCheckpointCallback,
    FileLoggerCallback,
)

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

# The validation fraction comes from training rows. The test data stays separate.
# Save the weights at the lowest validation loss. Stop after five stale epochs.
callbacks = [
    EarlyStoppingCallback(patience=5, monitor="val_loss"),
    ModelCheckpointCallback(monitor="val_loss"),
    FileLoggerCallback(),
]
model = GdWnnClassifier(
    size_hidden=10,
    wavelet_fn="morlet",
    act_output=None,
    epochs=50,
    batch_size=16,
    optim="Adam",
    optim_params=None,
    valid_rate=0.1,
    seed=42,
    verbose=False,
    callbacks=callbacks,
)
# Fit centers, scales and readout weights on the training partition.
model.fit(X=data.X_train, y=data.y_train)

# Stopping leaves the final epoch in memory. Restore the best validation checkpoint.
model.network_.load_state_dict(torch.load("best_model.pt", map_location="cpu", weights_only=True))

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
