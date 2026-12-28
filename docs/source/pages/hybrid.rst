Hybrid wavelet networks
=======================

A wavelet far from the observations can have a tiny gradient. A population
search can propose new centers even in that case. The cost is extra
network evaluations. Start with a gradient-only baseline on the same
split and choose what the population should optimize.

.. list-table::
   :header-rows: 1

   * - Family
     - Population searches
     - When gradient updates run
   * - Hybrid
     - Initial weights of a fixed :doc:`architecture <networks>`
     - Once the best candidate is known
   * - Memetic
     - A layout index and initial weights
     - Inside every evaluation and after selection
   * - Pruned
     - Which units to keep from a wide model
     - Before and after mask selection

All three use `MEALPY <https://doi.org/10.1016/j.sysarc.2023.102871>`_
for population search. Specify ``mha_optim`` and ``mha_params`` for this
phase, and ``optim`` and ``optim_params`` for final PyTorch training.
The papers below motivate parts of these estimators. Their datasets,
preprocessing and full experimental protocols differ from the examples.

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

**Research context.** Huang et al. (2018) combined fuzzy clustering,
genetic initialization and gradient refinement in a `fuzzy wavelet
network for water quality prediction <https://doi.org/10.1155/2018/8241342>`_.
The shared idea is to select a starting point globally, then refine it
locally. The Iris example uses PSO and ordinary wavelet layers without
fuzzy rules. Only the outer search changes the architecture. To compare
initialization alone, hold the architecture, split and Adam budget fixed.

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

**Research context.** Togelius, Gomez and Schmidhuber (2008) explored
`memetic climbing in topology and weight space <https://doi.org/10.1109/CEC.2008.4631241>`_.
Their work motivates searching structure and weights at different time
scales. Castillo et al. discuss `inheriting learned changes versus scoring
their effects <https://arxiv.org/abs/cs/0603004>`_. WaveletML uses the
second approach with a padded vector and deterministic SGD replay.

For example, with 30 active parameters out of 60 and a penalty of 0.02,
the fitness adds 0.01 to the loss. A 60-parameter layout must reduce loss
by more than 0.01 to win against it. Rescaling regression targets changes
the relative importance of this penalty.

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

**Research context.** Oussar and Dreyfus (2000) study `selecting wavelets
for initialization <https://doi.org/10.1016/S0925-2312(00)00295-2>`_.
Yang and Chen (2012) study `evolutionary construction and pruning
<https://doi.org/10.1016/j.neucom.2012.01.024>`_ in neural networks.
WaveletML starts with a trained set of units and only removes units.
It searches masks without retraining every candidate. A mask keeping
five of twenty units adds 0.005 to the loss at a penalty of 0.02.

The pruning example demonstrates parameter reduction. Its accuracy on one
split cannot establish an improvement over the original network.

Comparing training seeds
------------------------

Run the comparison from a source checkout with WaveletML installed::

    python -m examples.compare_hybrid_seeds

The :download:`comparison script <../../../examples/compare_hybrid_seeds.py>`
generates 240 synthetic samples and holds the same 60 test rows
out of all fits. Seeds 0 through 4 vary the internal split and training.
Each model gets the same 40 final Adam epochs. The hybrid models also get
five MEALPY generations with a population of ten. Warm-up, local learning
and network sizes differ, so the comparisons do not control for runtime.
The script prints each run, parameter count and elapsed fit time along with
mean test RMSE and sample standard deviation. Do not select a seed from
the test scores. Use independent datasets and repeat the outer splits
before drawing conclusions about generalization.
