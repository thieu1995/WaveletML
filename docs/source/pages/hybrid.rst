Hybrid wavelet networks
=======================

MEALPY initialization followed by gradient descent
---------------------------------------------------

Use ``HybridWnnClassifier`` or ``HybridWnnRegressor`` with any of the built-in
architectures. The estimator first reserves the validation rows, then evaluates
candidate weight vectors on the remaining training rows on CPU. The search
includes translations and dilations. Both phases minimize the same loss
(binary or multiclass cross entropy on logits, or mean squared error).

The winning vector becomes the starting point for the PyTorch optimizer.
No layers are reinitialized between phases. The gradient phase uses the
chosen device, minibatches and callbacks. The MEALPY bounds ``lb`` and ``ub``
(default -1 and 1) apply only during the search. Fine-tuning may move outside them.

.. code-block:: python

    from waveletml import HybridWnnRegressor

    model = HybridWnnRegressor(
        size_hidden=8, mha_optim="OriginalDE", mha_params={"epoch": 5, "pop_size": 10},
        optim="Adam", optim_params={"lr": 0.01}, epochs=30, seed=42, verbose=False,
    )
    model.fit(X_train, y_train)
    print(model.best_fitness_, model.loss_valid_[-1])

The two printed losses use different partitions. Compare models on a separate
test set. Inspect ``initial_weights_``, ``search_history_`` and ``loss_train_``
for the initial vector, best fitness by generation and minibatch training history.
Use ``mode="thread"`` or ``mode="process"`` for supported optimizers, and check
``search_mode_`` after fitting. Use only one level of parallelism with CV.

Selecting the architecture with cross-validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each candidate and fold runs both training phases. The example uses outer
differential evolution to choose the network and widths, inner PSO to
initialize parameters and Adam for fine-tuning. Scaling is fitted inside
each fold. Keep the final test rows out of both searches.

.. literalinclude:: ../../../examples/exam_hybrid.py
   :language: python

A related study used GA initialization and gradient refinement for a
`fuzzy wavelet network <https://doi.org/10.1155/2018/8241342>`_.
WaveletML applies the two stages to its own network classes.
