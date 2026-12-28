Installation and first models
=============================

Install this release from `PyPI <https://pypi.org/project/waveletml/>`_
and check the version in the same interpreter::

    python -m pip install waveletml==1.0.0
    python -c "import waveletml; print(waveletml.__version__)"

The examples use datasets bundled with scikit-learn. See :doc:`networks`
for the formulas and original papers. For more scripts, browse the
`examples folder <https://github.com/thieu1995/WaveletML/tree/main/examples>`_.

Classification with gradient descent
-------------------------------------

On Iris, a projection mixes four measurements before applying Morlet.
Adam fits the network by minimizing cross entropy. Each row returned by
``predict_proba`` has three entries in ``model.classes_`` order.
The test partition is held out before scaling. See :doc:`training` for
cross-validation and the :download:`callback example
<../../../examples/exam_callbacks.py>` for restoring the best checkpoint.

.. literalinclude:: ../../../examples/wavelet_weighted_linear/exam_GdWnnClassifier_multi.py
   :language: python
   :start-at: """Classify

Regression with a genetic algorithm
-----------------------------------

On the diabetes dataset, each hidden unit sums responses across ten features.
MEALPY's BaseGA evolves the centers, scales and readout parameters. The
training loss uses scaled targets. The example converts predictions back
before computing MAE and RMSE so both use the original target units.

.. literalinclude:: ../../../examples/wavelet_summation/exam_MhaWnnRegressor.py
   :language: python
   :start-at: """Predict

To combine population search and gradient updates, see :doc:`hybrid`.
