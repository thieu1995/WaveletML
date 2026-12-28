"""Bridge sklearn's public validation API and older Python 3.8 releases."""

try:
    from sklearn.utils.validation import validate_data as validate_data
except ImportError:  # scikit-learn < 1.6

    def validate_data(estimator, *args, **kwargs):
        return estimator._validate_data(*args, **kwargs)
