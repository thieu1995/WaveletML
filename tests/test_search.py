import pickle

import pytest
from sklearn.base import clone, is_classifier
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from waveletml import DataTransformer, GdWnnClassifier, MhaWnnSearchCV


@pytest.mark.parametrize("conditional", [False, True])
def test_model_selection(conditional):
    X, y = load_iris(return_X_y=True)
    estimator = make_pipeline(
        DataTransformer(), GdWnnClassifier(epochs=2, seed=0, verbose=False, valid_rate=None)
    )
    grid = {
        "gdwnnclassifier__size_hidden": [4, 6],
        "datatransformer__scaling_methods": ["minmax", "standard"],
    }
    if conditional:
        grid = [
            grid,
            {
                "gdwnnclassifier__wnn_type": ["CustomWaveletDeepNetwork"],
                "gdwnnclassifier__size_hidden": [(4, 3)],
            },
        ]
    search = MhaWnnSearchCV(
        estimator, grid, cv=2, optim_params={"epoch": 1, "pop_size": 5}, scoring="accuracy", seed=0
    )
    search.fit(X, y)
    assert is_classifier(search)
    assert search.best_score_ == search.search_history_[-1]
    params = search.cv_results_["params"]
    assert len(params) == len(set(map(str, params)))
    for candidate, mean in zip(params, search.cv_results_["mean_test_score"]):
        expected = cross_val_score(clone(estimator).set_params(**candidate), X, y, cv=2)
        assert mean == pytest.approx(expected.mean())
    assert clone(search).fit(X, y).best_params_ == search.best_params_
    assert pickle.loads(pickle.dumps(search)).predict_proba(X).shape == (150, 3)
