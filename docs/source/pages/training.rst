Training and model selection
============================

Choosing a network
------------------

Start with :doc:`networks` to choose a hidden representation. Supply
the class or its name as ``wnn_type``. The network classes are PyTorch
modules. For the sklearn interface, choose a classifier or regressor from
one of five families. GD and MHA use a single training strategy. The
:doc:`hybrid` guide covers Hybrid, Memetic and Pruned estimators.

What the optimizer sees
-----------------------

* **GD** uses mini-batches with MSE for regression and cross entropy for
  classification. With ``valid_rate=0.1``, the estimator holds out 10% of the
  rows passed to fit, stratifying classification labels. The split must have
  enough samples per class. Early stopping monitors validation loss and
  keeps the weights of the stopping epoch. The :download:`callback example
  <../../../examples/exam_callbacks.py>` saves and restores the best weights.
* **MHA** optimizes the flat vector of trainable weights, translations and
  scales on all rows supplied to fit. Bounds default to [-1, 1]. Set
  ``obj_name`` to select the training metric. Accuracy and MSE are the defaults.
  The optimizer accepts a MEALPY class name or instance. Use a small
  ``optim_params={"epoch": 5, "pop_size": 10}`` for a first experiment.
* **MhaWnnSearchCV** uses MEALPY to choose parameters from discrete candidates.
  It maximizes a single sklearn score and refits the selected configuration
  on the training partition. Use a negative loss scorer to minimize error.
  The search may visit only part of the grid. Check ``cv_results_`` to see
  evaluated configurations and ``search_history_`` for best scores per epoch.

Reserve the final test partition before searching. Keep fitted transforms
inside the pipeline so each CV fold learns its own scaling. Pipeline steps
run before the estimator's internal validation split. For independent
validation of preprocessing, use CV on the whole pipeline with
``valid_rate=None``, as below. For time series, reserve the latest observations
for testing, use a chronological splitter such as ``TimeSeriesSplit``, and
disable the random internal split.

.. literalinclude:: ../../../examples/exam_search.py
   :language: python

Seeds and parallelism
---------------------

Use an integer seed (including zero) for repeatable initialization, minibatch
ordering, validation and MEALPY sampling. Set the search and estimator seeds
separately. Use fixed CV folds or a splitter with an integer random state.
Record package versions and hardware. Results may change across devices,
algorithms, modes or library versions. Custom layers with stochastic forward
passes need their own random-state handling.

MEALPY's ``single`` mode updates sequentially. ``swarm`` evaluates a generation
sequentially before updating. For parallel fitness evaluation, use
``mode="thread"`` or ``mode="process"`` with ``n_workers=2`` on a supported
algorithm such as OriginalDE. Check ``model.optimizer.mode`` for fallback.
Guard process entry points with ``if __name__ == "__main__":``. Parallel
workers need separate model copies. Avoid nested process pools. Search
itself proposes candidates sequentially and can parallelize folds via
``n_jobs``.

Metrics
-------

Use ``model.scores(X, y, ["BAS", "F1S", "AUC", "CEL", "ECE"])`` for
classification. Probability metrics receive probabilities in class order.
Multiclass label metrics use weighted averaging where applicable.
For regression try ``["MAE", "RMSE", "WAPE", "R2"]``. Inspect
``MhaWnnClassifier.SUPPORTED_CLS_OBJECTIVES`` and
``MhaWnnRegressor.SUPPORTED_REG_OBJECTIVES`` for available directions.
Some metrics require specific target domains or multiple classes per fold.

How the search relates to the literature
----------------------------------------

Wang et al. (2014) used `improved particle swarm optimization for a WNN
<https://doi.org/10.1155/2014/521629>`_ in a cutting-load identification task.
The related idea in ``MhaWnnClassifier`` and ``MhaWnnRegressor`` is to
score whole networks without differentiating the loss. WaveletML uses
`MEALPY <https://doi.org/10.1016/j.sysarc.2023.102871>`_ optimizers.
Selecting ``OriginalPSO`` runs standard PSO. It does not implement the
paper's modified swarm or its sensor pipeline.

Kobayashi and Torioka (1997) studied genetic selection of wavelet windows
in `Designing Wavelet Networks Using Genetic Algorithms
<https://www.ist.aichi-pu.ac.jp/~koba/files/EUFIT97.pdf>`_. In contrast,
``MhaWnnSearchCV`` selects *estimator configurations*. Its default
optimizer is `differential evolution (Storn and Price, 1997)
<https://doi.org/10.1023/A:1008202821328>`_. WaveletML supplies the
discrete grid mapping and the fold evaluation. For example, two distinct
configurations with three folds require six fits plus one optional refit.
Repeated visits to an evaluated configuration reuse its score.

Building versioned documentation
--------------------------------

Use a full checkout with the release tags. From the repository root run::

    git fetch origin tag v0.1.0 tag v0.2.0
    python -m pip install -r docs/requirements.txt
    sphinx-build -W -b html docs/source docs/build/html

Each HTML build contains the archived guides and API pages. To add a release,
record its tag's commit in ``docs/source/versions.py`` and fetch the tag in
``.readthedocs.yaml``. Hosted Read the Docs version slugs are managed separately.
