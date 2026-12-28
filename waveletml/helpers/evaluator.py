#!/usr/bin/env python
# Created by "Thieu" at 03:50, 19/05/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from permetrics.regression import RegressionMetric
from permetrics.classification import ClassificationMetric
from functools import partial
import numpy as np
from sklearn.preprocessing import LabelEncoder

PROBABILITY_METRICS = {
    "TKAS",
    "APS",
    "ECE",
    "MCE",
    "ROC-AUC",
    "ROC",
    "AUC",
    "GINI",
    "CEL",
    "HGL",
    "KLDL",
    "BSL",
}


def get_metrics(problem, y_true, y_pred, metrics=None, testcase="test"):
    """
    Calculates metrics for regression or classification tasks.

    This function takes the true labels (y_true), predicted labels (y_pred), problem type
    (regression or classification), a dictionary or list of metrics to calculate, and an
    optional test case name. It returns a dictionary containing the calculated metrics with
    descriptive names.

    Args:
        problem (str): The type of problem, either "regression" or "classification".
        y_true (array-like): The true labels.
        y_pred (array-like): The predicted labels.
        metrics (dict or list, optional): A dictionary or list of metrics to calculate. Defaults to None.
        testcase (str, optional): An optional test case name to prepend to the metric names. Defaults to "test".

    Returns:
        dict: A dictionary containing the calculated metrics with descriptive names.

    Raises:
        ValueError: If the `metrics` parameter is not a list or dictionary.
    """
    if problem == "regression":
        evaluator = RegressionMetric(y_true, y_pred)
        paras = [
            {},
        ] * len(
            metrics
        )  # Create empty parameter lists for metrics
    else:
        evaluator = ClassificationMetric(y_true, y_pred)
        paras = [
            {"average": "weighted"},
        ] * len(
            metrics
        )  # Set default parameters for classification metrics
    if type(metrics) is dict:
        result = evaluator.get_metrics_by_dict(metrics)  # Calculate metrics using a dictionary
    elif type(metrics) in (tuple, list):
        result = evaluator.get_metrics_by_list_names(
            metrics, paras
        )  # Calculate metrics using a list of names and parameters
    else:
        raise ValueError("metrics parameter should be a list or dict")
    final_result = {}
    for key, value in result.items():
        if testcase is None or testcase == "":
            final_result[f"{key}"] = value  # Add metric name without test case prefix if not provided
        else:
            final_result[f"{key}_{testcase}"] = value  # Add metric name with test case prefix
    return final_result


def get_all_regression_metrics():
    """
    Gets a dictionary of all supported regression metrics.

    This function returns a dictionary where keys are metric names and values are their optimization types ("min" or "max").

    Returns:
        dict: A dictionary containing all supported regression metrics.
    """
    UNUSED_METRICS = ("RE", "RB", "AE", "SE", "SLE")  # List of unused metrics
    dict_results = {}
    for key, value in RegressionMetric.SUPPORT.items():
        if (key not in UNUSED_METRICS) and (value["type"] in ("min", "max")):
            dict_results[key] = value["type"]
    return dict_results


def get_all_classification_metrics():
    """
    Gets a dictionary of all supported classification metrics.

    This function returns a dictionary where keys are metric names and values are their optimization types ("min" or "max").

    Returns:
        dict: A dictionary containing all supported classification metrics.
    """
    dict_results = {}
    for key, value in ClassificationMetric.SUPPORT.items():
        if value["type"] in ("min", "max"):
            dict_results[key] = value["type"]  # Add supported metrics and their optimization types
    return dict_results


def _score(estimator, X, y, *, metric, name, sign):
    if metric is ClassificationMetric and name in PROBABILITY_METRICS:
        encoder = LabelEncoder().fit(estimator.classes_)
        y = encoder.transform(y)
        prediction = estimator.predict_proba(X)
    else:
        prediction = estimator.predict(X)
    value = metric(np.asarray(y), prediction).get_metric_by_name(name)[name]
    return sign * float(np.mean(value))


def get_metric_sklearn(task="classification", metric_names=None):
    """Return sklearn scorers, negating loss metrics for maximization."""
    if task == "classification":
        metric, directions = ClassificationMetric, get_all_classification_metrics()
    elif task == "regression":
        metric, directions = RegressionMetric, get_all_regression_metrics()
    else:
        raise ValueError("Expected classification or regression.")
    return {
        name: partial(_score, metric=metric, name=name, sign=1 if directions[name] == "max" else -1)
        for name in metric_names
        if name in directions
    }
