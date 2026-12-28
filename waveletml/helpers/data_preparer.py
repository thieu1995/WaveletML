#!/usr/bin/env python
# Created by "Thieu" at 03:49, 19/05/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, TransformerMixin, OneToOneFeatureMixin
from waveletml.helpers._validation import validate_data
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler
from waveletml.helpers.data_scaler import (
    LabelEncoder,
    Log1pScaler,
    LogeScaler,
    SqrtScaler,
    SinhArcSinhScaler,
    BoxCoxScaler,
    YeoJohnsonScaler,
)


class TimeSeriesDifferencer:
    """
    A class for applying and reversing differencing on time series data.

    Differencing helps remove trends and seasonality from time series for better modeling.
    """

    def __init__(self, interval=1):
        """
        Initialize the differencer with a specified interval.

        Parameters
        ----------
        interval : int
            The lag interval to use for differencing. Must be >= 1.
        """
        if interval < 1:
            raise ValueError("Interval for differencing must be at least 1.")
        self.interval = interval
        self.original_data = None

    def difference(self, X):
        """
        Apply differencing to the input time series.

        Parameters
        ----------
        X : array-like
            The original time series data.

        Returns
        -------
        np.ndarray
            The differenced time series of length (len(X) - interval).
        """
        X = np.asarray(X)
        if X.ndim != 1:
            raise ValueError("Input must be a one-dimensional array.")
        self.original_data = X.copy()
        return np.array([X[i] - X[i - self.interval] for i in range(self.interval, len(X))])

    def inverse_difference(self, diff_data):
        """
        Reverse the differencing transformation using the stored original data.

        Parameters
        ----------
        diff_data : array-like
            The differenced data to invert.

        Returns
        -------
        np.ndarray
            The reconstructed original data (excluding the first `interval` values).

        Raises
        ------
        ValueError
            If the original data is not available.
        """
        if self.original_data is None:
            raise ValueError("Original data is required for inversion. Call difference() first.")
        diff_data = np.asarray(diff_data)
        return np.array(
            [
                diff_data[i - self.interval] + self.original_data[i - self.interval]
                for i in range(self.interval, len(self.original_data))
            ]
        )


class FeatureEngineering:
    """
    A class for performing custom feature engineering on numeric datasets.
    """

    def __init__(self):
        """
        Initialize the FeatureEngineering class.

        Currently, this class has no parameters but can be extended in the future.
        """
        pass

    def create_threshold_binary_features(self, X, threshold):
        """
        Add binary indicator columns to mark values below a given threshold.
        Each original column is followed by a new column indicating whether
        each value is below the threshold (1 if True, 0 otherwise).

        Parameters
        ----------
        X : numpy.ndarray
            The input 2D matrix of shape (n_samples, n_features).

        threshold : float
            The threshold value used to determine binary flags.

        Returns
        -------
        numpy.ndarray
            A new 2D matrix of shape (n_samples, 2 * n_features),
            where each original column is followed by its binary indicator column.

        Raises
        ------
        ValueError
            If `X` is not a NumPy array or not 2D.
            If `threshold` is not a numeric type.
        """
        if not isinstance(X, np.ndarray):
            raise ValueError("Input X should be a NumPy array.")
        if X.ndim != 2:
            raise ValueError("Input X must be a 2D array.")
        if not isinstance(threshold, (int, float)):
            raise ValueError("Threshold should be a numeric value.")

        # Create a new matrix to hold original and new binary columns
        X_new = np.zeros((X.shape[0], X.shape[1] * 2), dtype=X.dtype)

        for idx in range(X.shape[1]):
            feature_values = X[:, idx]
            indicator_column = (feature_values < threshold).astype(int)
            X_new[:, idx * 2] = feature_values
            X_new[:, idx * 2 + 1] = indicator_column

        return X_new


class DataTransformer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """
    The class is used to transform data using different scaling techniques.

    Parameters
    ----------
    scaling_methods : str, tuple, list, or np.ndarray
        The name of the scaler you want to use. Supported scaler names are: 'standard', 'minmax', 'max-abs',
        'log1p', 'loge', 'sqrt', 'sinh-arc-sinh', 'robust', 'box-cox', 'yeo-johnson'.

    list_dict_paras : dict or list of dict
        The parameters for the scaler. If you have only one scaler, please use a dict. Otherwise, please use a list of dict.
    """

    SUPPORTED_SCALERS = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "max-abs": MaxAbsScaler,
        "log1p": Log1pScaler,
        "loge": LogeScaler,
        "sqrt": SqrtScaler,
        "sinh-arc-sinh": SinhArcSinhScaler,
        "robust": RobustScaler,
        "box-cox": BoxCoxScaler,
        "yeo-johnson": YeoJohnsonScaler,
    }

    def __init__(self, scaling_methods=("standard",), list_dict_paras=None):
        """
        Initialize the DataTransformer.

        Parameters
        ----------
        scaling_methods : str or list/tuple of str
            One or more scaling methods to apply in sequence.
            Must be keys in SUPPORTED_SCALERS.

        list_dict_paras : dict or list of dict, optional
            Parameters for each scaler. If only one method is provided,
            a single dict is expected. If multiple methods are provided,
            a list of parameter dictionaries should be given.
        """
        self.scaling_methods = scaling_methods
        self.list_dict_paras = list_dict_paras

    @property
    def scalers(self):
        return self.scalers_

    @staticmethod
    def _ensure_2d(X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)  # convert (n,) to (n, 1)
        elif X.ndim != 2:
            raise ValueError(f"Input X must be 1D or 2D, but got shape {X.shape}")
        return X

    def _get_scaler(self, technique, paras):
        if technique in self.SUPPORTED_SCALERS.keys():
            if not isinstance(paras, dict):
                raise TypeError("Each scaler requires a parameter dictionary.")
            return self.SUPPORTED_SCALERS[technique](**paras)
        else:
            raise ValueError(
                f"Unsupported scaling technique: '{technique}'. Supported techniques: {list(self.SUPPORTED_SCALERS)}"
            )

    def fit(self, X, y=None):
        """
        Fit the sequence of scalers on the data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input data.

        y : Ignored
            Not used, exists for compatibility with sklearn's pipeline.

        Returns
        -------
        self : object
            Fitted transformer.
        """
        X = validate_data(self, X)
        methods = [self.scaling_methods] if isinstance(self.scaling_methods, str) else self.scaling_methods
        params = self.list_dict_paras
        if params is None:
            params = [{} for _ in methods]
        elif isinstance(params, dict):
            params = [params]
        if len(methods) == 0 or len(methods) != len(params):
            raise ValueError("Provide one parameter dictionary per scaling method.")
        scalers = [self._get_scaler(name, args) for name, args in zip(methods, params)]
        for scaler in scalers:
            X = scaler.fit_transform(X)
        self.scalers_ = scalers
        return self

    def transform(self, X):
        """
        Transform the input data using the sequence of fitted scalers.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input data to transform.

        Returns
        -------
        X_transformed : array-like
            Transformed data.
        """
        check_is_fitted(self, "scalers_")
        X = validate_data(self, X, reset=False)
        for scaler in self.scalers_:
            X = scaler.transform(X)
        return X

    def inverse_transform(self, X):
        """
        Reverse the transformations applied to the data.

        Parameters
        ----------
        X : array-like
            Transformed data to invert.

        Returns
        -------
        X_original : array-like
            Original data before transformation.
        """
        X = self._ensure_2d(X)
        check_is_fitted(self, "scalers_")
        for scaler in reversed(self.scalers_):
            X = scaler.inverse_transform(X)
        return X


class Data:
    """
    The structure of our supported Data class

    Parameters
    ----------
    X : np.ndarray
        The features of your data

    y : np.ndarray
        The labels of your data
    """

    SUPPORT = {"scaler": list(DataTransformer.SUPPORTED_SCALERS.keys())}

    def __init__(self, X=None, y=None, name="Unknown"):
        self.X = X
        self.y = y
        self.name = name
        self.X_train, self.y_train, self.X_test, self.y_test = None, None, None, None

    @staticmethod
    def scale(X, scaling_methods=("standard",), list_dict_paras=None):
        if np.ndim(X) == 1:
            X = np.asarray(X).reshape(-1, 1)
        if np.ndim(X) != 2:
            raise TypeError("Invalid X data type. It should be array-like with shape (n samples, m features)")
        scaler = DataTransformer(scaling_methods=scaling_methods, list_dict_paras=list_dict_paras)
        data = scaler.fit_transform(X)
        return data, scaler

    @staticmethod
    def encode_label(y):
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1:
            raise TypeError("Invalid y data type. It should be a vector / array-like with shape (n samples,)")
        scaler = LabelEncoder()
        data = scaler.fit_transform(y)
        return data, scaler

    def split_train_test(
        self, test_size=0.2, train_size=None, random_state=41, shuffle=True, stratify=None, inplace=True
    ):
        """
        Split into train and test partitions. With inplace=False return the four arrays without modifying this object.
        """
        split = train_test_split(
            self.X,
            self.y,
            test_size=test_size,
            train_size=train_size,
            random_state=random_state,
            shuffle=shuffle,
            stratify=stratify,
        )
        if not inplace:
            return tuple(split)
        self.X_train, self.X_test, self.y_train, self.y_test = split

    def set_train_test(self, X_train=None, y_train=None, X_test=None, y_test=None):
        """
        Function use to set your own X_train, y_train, X_test, y_test in case you don't want to use our split function

        Parameters
        ----------
        X_train : np.ndarray
        y_train : np.ndarray
        X_test : np.ndarray
        y_test : np.ndarray
        """
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        return self
