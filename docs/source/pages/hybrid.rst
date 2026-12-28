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

Pruning between two gradient phases
------------------------------------

Use ``PrunedWnnClassifier`` or ``PrunedWnnRegressor`` when the deployment
budget limits the number of hidden units. The estimator supports the
weighted linear, product, summation, expansion and shortcut networks.
It starts with ``size_hidden`` units and trains all of them for
``warmup_epochs`` full-batch steps on CPU.

MEALPY assigns a real score to each unit. Positive scores retain a unit.
If the resulting count violates ``min_hidden`` or ``max_hidden``, the highest
scores are kept up to the nearest allowed count. Set both limits to the
same value for a fixed budget. The default upper limit allows the full
network to survive.

Candidate fitness is the masked validation loss plus ``complexity_penalty``
times the fraction of units kept. When ``valid_rate=None``, the search uses
training loss. Validation helps select the mask, so evaluate the final model
on a separate test partition. As with other estimators, a pipeline fits
preprocessing before the internal split. Use outer CV for an independent
estimate that includes preprocessing.

The selected network contains only the retained wavelets and their readout
columns. Expansion units keep a block of columns, one per input feature.
The linear shortcut and output bias are preserved. The final optimizer starts
fresh from the transferred weights. It uses the same optimizer configuration
as warm-up, with mini-batches and callbacks. Compare ``warmup_history_``,
``search_history_`` and ``loss_train_`` to inspect the separate phases.

.. literalinclude:: ../../../examples/exam_pruned.py
   :language: python

Related work includes `wavelet initialization by selection
<https://www.neurones.espci.fr/Francais.Docs/dossier_recherche/Articles_PS/initialisation.pdf>`_
and `evolutionary construction and pruning
<https://www.sciencedirect.com/science/article/pii/S0925231212001154>`_.
The pruning example demonstrates parameter reduction. Its accuracy on one
split cannot establish an improvement over the original network.

Comparing training seeds
------------------------

Run the comparison from a source checkout with WaveletML installed::

    python -m examples.compare_hybrid_seeds

The script generates 240 synthetic samples and holds the same 60 test rows
out of all fits. Seeds 0 through 4 vary the internal split and training.
Each model gets the same 40 final Adam epochs. The hybrid models also get
five MEALPY generations with a population of ten. Warm-up, local learning
and network sizes differ, so the comparisons do not control for runtime.
The script prints each run, parameter count and elapsed fit time along with
mean test RMSE and sample standard deviation. Do not select a seed from
the test scores. Use independent datasets and repeat the outer splits
before drawing conclusions about generalization.
