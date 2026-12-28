"""Shared sklearn validation, prediction, evaluation and persistence."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, MultiOutputMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted
from permetrics import RegressionMetric, ClassificationMetric
from waveletml.models import custom_wnn
from waveletml.helpers.evaluator import PROBABILITY_METRICS, metric_value
from waveletml.helpers._validation import validate_data


def probabilities(logits):
    """Convert network logits to sklearn column order."""
    if logits.shape[1] == 1:
        positive = logits.sigmoid()
        return torch.cat((1 - positive, positive), dim=1)
    return logits.softmax(dim=1)


class BaseModel(BaseEstimator):
    """Common interface for WaveletML estimators."""

    # Keep the pre-1.0 names available while exposing sklearn fitted attributes.
    @property
    def network(self):
        return self.network_

    @property
    def optimizer(self):
        return self.optimizer_

    @property
    def loss_train(self):
        return self.loss_train_

    @property
    def task(self):
        return self.task_

    @task.setter
    def task(self, value):
        self.task_ = value

    @property
    def size_input(self):
        return self.n_features_in_

    @property
    def size_output(self):
        return self.size_output_

    @property
    def wnn_model(self):
        return type(self.network_)

    def _prepare(self, X, y):
        self._fitted = False
        if self._classification and np.asarray(y).ndim == 2 and np.shape(y)[1] > 1:
            y = np.asarray(y)
            if not (np.isin(y, [0, 1]).all() and (y.sum(axis=1) == 1).all()):
                raise ValueError("Expected labels or a one-hot matrix.")
            y = y.argmax(axis=1)
        X, y = validate_data(
            self,
            X,
            y,
            dtype=np.float32 if self._classification else np.float64,
            multi_output=not self._classification,
            y_numeric=not self._classification,
        )
        if self._classification:
            check_classification_targets(y)
            self.encoder_ = LabelEncoder().fit(y)
            self.classes_ = self.encoder_.classes_
            if len(self.classes_) < 2:
                raise ValueError("Got one class. Training requires at least two classes.")
            y = self.encoder_.transform(y)
            self.size_output_ = 1 if len(self.classes_) == 2 else len(self.classes_)
            self.task_ = "binary_classification" if self.size_output_ == 1 else "classification"
            if self.act_output not in (
                None,
                "None",
                "Identity",
                "Sigmoid" if self.size_output_ == 1 else "Softmax",
            ):
                raise ValueError(
                    "Use act_output=None for classification. Probability conversion is automatic."
                )
        else:
            self.size_output_ = 1 if y.ndim == 1 else y.shape[1]
            self.task_ = "regression" if self.size_output_ == 1 else "multi_regression"
            self._flat_target = y.ndim == 1
        self.loss_train_ = []
        return X, y

    def _new_network(self, *, hidden_dim=None):
        cls = self.wnn_type
        if cls is None:
            cls = custom_wnn.CustomWaveletWeightedLinearNetwork
        if isinstance(cls, str):
            cls = getattr(custom_wnn, cls, None)
        if (
            not isinstance(cls, type)
            or not issubclass(cls, custom_wnn.BaseCustomWNN)
            or cls is custom_wnn.BaseCustomWNN
        ):
            raise ValueError("wnn_type must name a concrete BaseCustomWNN subclass.")
        network = cls(
            input_dim=self.n_features_in_,
            hidden_dim=self.size_hidden if hidden_dim is None else hidden_dim,
            output_dim=self.size_output_,
            wavelet_fn=self.wavelet_fn,
            act_output=None if self._classification else self.act_output,
            seed=self.seed,
        )

        # Float64 regression limits roundoff differences between batch and
        # individual predictions. Apple MPS only supports single precision.
        if not self._classification and getattr(self, "device_", torch.device("cpu")).type != "mps":
            network.double()
        return network

    def __sklearn_is_fitted__(self):
        return getattr(self, "_fitted", False)

    @torch.no_grad()
    def _output(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float32 if self._classification else np.float64)
        self.network_.eval()
        param = next(self.network_.parameters())
        return self.network_(torch.tensor(X, device=param.device, dtype=param.dtype)).cpu()

    def evaluate(self, y_true, y_pred, list_metrics=None):
        """Evaluate supplied labels, probabilities or regression predictions with PerMetrics."""
        names = self._defaults if list_metrics is None else list_metrics
        if self._classification and np.asarray(y_pred).ndim == 2 and np.shape(y_pred)[1] > 1:
            encoder = self.encoder_ if hasattr(self, "encoder_") else LabelEncoder().fit(y_true)
            y_true = encoder.transform(y_true)
            return {
                name: metric_value(
                    ClassificationMetric(
                        y_true, y_pred if name in PROBABILITY_METRICS else np.argmax(y_pred, axis=1)
                    ),
                    name,
                )
                for name in names
            }
        evaluator = self.metric_class(np.asarray(y_true), np.asarray(y_pred))
        return {name: metric_value(evaluator, name) for name in names}

    def scores(self, X, y, list_metrics=None):
        """Evaluate multiple metrics, automatically selecting probabilities when required."""
        pred = self.predict_proba(X) if self._classification else self.predict(X)
        return self.evaluate(y, pred, list_metrics)

    def save_training_loss(self, save_path="history", filename="loss.csv"):
        """
        Save training loss history to a CSV file.

        Parameters
        ----------
        save_path : str, optional
            Path to save the file (default: "history").
        filename : str, optional
            Filename for saving loss history (default: "loss.csv").
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if getattr(self, "loss_train", None) is None:
            print(f"{self.__class__.__name__} model doesn't have training loss!")
        else:
            data = {"epoch": list(range(1, len(self.loss_train_) + 1)), "loss": self.loss_train_}
            pd.DataFrame(data).to_csv(f"{save_path}/{filename}", index=False)

    def save_evaluation_metrics(
        self, y_true, y_pred, list_metrics=None, save_path="history", filename="metrics.csv"
    ):
        """
        Save evaluation metrics to a CSV file.

        Parameters
        ----------
        y_true : array-like
            Ground truth values.
        y_pred : array-like
            Model predictions.
        list_metrics : list of str, optional
            Metrics for evaluation (defaults depend on task).
        save_path : str, optional
            Path to save the file (default: "history").
        filename : str, optional
            Filename for saving metrics (default: "metrics.csv").
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        results = self.evaluate(y_true, y_pred, list_metrics)
        df = pd.DataFrame.from_dict(results, orient="index").T
        df.to_csv(f"{save_path}/{filename}", index=False)

    def save_y_predicted(self, X, y_true, save_path="history", filename="y_predicted.csv"):
        """
        Save true and predicted values to a CSV file.

        Parameters
        ----------
        X : array-like or torch.Tensor
            Input features.
        y_true : array-like
            True values.
        save_path : str, optional
            Path to save the file (default: "history").
        filename : str, optional
            Filename for saving predicted values (default: "y_predicted.csv").
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        y_pred = self.predict(X)
        data = {}
        for prefix, values in (("y_true", y_true), ("y_pred", y_pred)):
            columns = np.asarray(values).reshape(len(y_pred), -1)
            for i, col in enumerate(columns.T):
                data[prefix if columns.shape[1] == 1 else f"{prefix}_{i}"] = col
        pd.DataFrame(data).to_csv(f"{save_path}/{filename}", index=False)

    def save_model(self, save_path="history", filename="model.pkl"):
        """
        Save the trained model to a pickle file.

        Parameters
        ----------
        save_path : str, optional
            Path to save the model (default: "history").
        filename : str, optional
            Filename for saving model, with ".pkl" extension (default: "model.pkl").
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if filename[-4:] != ".pkl":
            filename += ".pkl"
        with open(Path(save_path) / filename, "wb") as stream:
            pickle.dump(self, stream)

    @staticmethod
    def load_model(load_path="history", filename="model.pkl"):
        """
        Load a model from a pickle file.

        Parameters
        ----------
        load_path : str, optional
            Path to load the model from (default: "history").
        filename : str, optional
            Filename of the saved model (default: "model.pkl").

        Returns
        -------
        BaseModel
            The loaded model.
        """
        if filename[-4:] != ".pkl":
            filename += ".pkl"
        with open(Path(load_path) / filename, "rb") as stream:
            return pickle.load(stream)


class WnnClassifierMixin(ClassifierMixin):
    _classification = True
    _defaults = ("AS", "RS")
    metric_class = ClassificationMetric

    def predict_proba(self, X):
        """Return one probability per class in ``classes_`` order."""
        logits = self._output(X)
        if self.task_ not in ("classification", "binary_classification"):
            raise ValueError("predict_proba is only available for classification tasks.")
        return probabilities(logits).numpy()

    def predict(self, X):
        """Return predictions in the original label space."""
        indices = self.predict_proba(X).argmax(axis=1)
        return self.classes_[indices]


class WnnRegressorMixin(MultiOutputMixin, RegressorMixin):
    _classification = False
    _defaults = ("MSE", "MAE")
    metric_class = RegressionMetric

    def predict(self, X):
        """Return predictions with the same target rank as in fit."""
        pred = self._output(X).numpy().astype(np.float64, copy=False)
        return pred.ravel() if self._flat_target else pred
