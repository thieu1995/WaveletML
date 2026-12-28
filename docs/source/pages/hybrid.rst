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

Joint topology and weight search
--------------------------------

Choose ``MemeticWnnRegressor`` or ``MemeticWnnClassifier`` to evolve both the
layout and initial weights in one search. The default network stacks wavelet
projections. Set ``size_hidden=((8,), (12, 6), (12, 8, 4))`` to compare one,
two and three hidden layers. For a single-layer architecture, use integer
candidates, e.g. ``wnn_type=CustomWaveletShortcutNetwork, size_hidden=[4, 8]``.

Each candidate starts with a layout index, followed by as many real coordinates
as the largest network has parameters. The selected network uses only the
prefix it needs. Larger networks therefore cost more memory even if rarely
selected. Any vector bounds must match the largest parameter count.

#. Decode the layout and load its weights into a private copy.
#. Take ``local_steps`` full-batch SGD steps of size ``local_lr`` on training rows.
#. Evaluate the locally trained network on the fixed validation split.
   Minimize loss plus ``complexity_penalty * active_parameters / largest_parameter_count``.
   Zero disables the penalty. Its units are those of the loss.
#. Replay the winning vector's local updates, then fine-tune with the
   requested PyTorch optimizer. Callbacks run during this final phase only.

This is Baldwinian learning. Scores reflect local learning, while the
population keeps the original candidate vectors. Compare
``evolved_weights_``, ``initial_weights_`` and ``network_.get_weights()``
to inspect the three stages. ``best_index_`` indexes both ``size_hidden``
and ``parameter_counts_``. The search may visit only a subset of the layouts.

Validation participates in selection, so report performance on unseen
test rows. With ``valid_rate=None``, selection uses training loss. Use
outer CV to evaluate the entire procedure. Use deterministic network
layers so that replaying a candidate reproduces its local updates.

.. literalinclude:: ../../../examples/exam_memetic.py
   :language: python

For background, see the `memetic climber <https://people.idsia.ch/~juergen/Togelius2008memetic.pdf>`_
on learning topology and weights at different time scales and
`Lamarckian evolution and the Baldwin effect <https://arxiv.org/abs/cs/0603004>`_.
The padded representation and training schedule here are WaveletML design choices.
