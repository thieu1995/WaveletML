How the six networks work
=========================

A wavelet neuron responds to a region of its input. Its **center** moves
the region and its **scale** changes the width. Training can move both.
The architecture decides how the neurons combine features. The estimator
decides how to train them. For example, changing ``GdWnnRegressor`` to
``HybridWnnRegressor`` changes the optimizer while keeping the same
``wnn_type``. These networks operate directly on feature vectors. No
discrete wavelet transform of the dataset is required.

Zhang and Benveniste's `Wavelet networks (1992)
<https://doi.org/10.1109/72.165591>`_ introduces the idea of training
translated and dilated wavelet units for function approximation. This
guide describes the actual WaveletML formulas. The names, scaling
conventions and training budgets below are specific to this library.

Wavelet functions
-----------------

For a scalar input :math:`u`, the normalized coordinate is
:math:`z=(u-b)/a`. Here :math:`b` is a center and :math:`a` a signed scale.
WaveletML clamps the magnitude of the denominator to at least
:math:`10^{-6}`, treating zero as positive.

* ``morlet`` computes :math:`\cos(1.75z)\exp(-z^2/2)`. Try it for local
  oscillations. This is the default.
* ``mexican_hat`` computes :math:`(1-z^2)\exp(-z^2/2)`. It has a central
  peak and a negative response on each side.
* ``haar`` (alias ``db1``) returns +1 on :math:`[-0.5,0)`, -1 on
  :math:`[0,0.5)` and zero elsewhere. Its comparisons block gradients to
  the centers, scales and input projections. Choose a population search to
  move those parameters, or a smooth wavelet for end-to-end backpropagation.

Standardize features using only training data. When most observations fall
far from a unit's center, both its response and its gradient can be tiny.
Inspect feature ranges and compare validation scores before adding units.

Weighted projection
-------------------

``CustomWaveletWeightedLinearNetwork`` first learns a direction for each
unit. The wavelet sees the projection onto that direction.

.. math::

   h_j(x)=\psi\left(\frac{w_j^\top x-b_j}{a_j}\right), \qquad f(x)=Vh(x)+c.

This is the default. It can respond to a combination such as the difference
between two measurements. Each unit learns one center and scale regardless
of the number of inputs. Try the :download:`Iris classification script
<../../../examples/wavelet_weighted_linear/exam_GdWnnClassifier_multi.py>`.

Product and shortcut
--------------------

The other single-layer networks evaluate a separate response for every
unit :math:`j` and feature :math:`i`.

.. math::

   r_{ji}=\psi\left(\frac{x_i-b_{ji}}{a_{ji}}\right)

``CustomWaveletProductNetwork`` uses :math:`h_j=\prod_i r_{ji}` with
:math:`f=Vh+c`. One small response suppresses the product. This can capture
joint conditions in a few features, but products may vanish as the number
of features grows. Try the :download:`product example
<../../../examples/wavelet_product/exam_GdWnnClassifier_multi.py>`.

``CustomWaveletShortcutNetwork`` adds :math:`Sx` to give
:math:`f=Vh+c+Sx`. A linear trend can pass through even when the wavelet
responses vanish. The shortcut has no separate bias. The output activation,
if configured, is applied once to the sum.

Alexandridis, Kampouridis and Cramer (2017) describe both the product
construction and a direct input path in `section 3.3.1
<https://kar.kent.ac.uk/57441/1/2017%20-%20IJF.pdf>`_ of their
`study on temperature derivatives <https://doi.org/10.1016/j.ijforecast.2016.07.002>`_.
The product class isolates the nonlinear term plus a bias. The shortcut
class includes the linear term as well. The example uses Iris data and
does not reproduce the temperature forecasting experiment.

Summation and expansion
-----------------------

These two WaveletML variants use the same responses :math:`r_{ji}`.
With two features and responses 0.8 and 0.1 in a unit, the product above
is 0.08. The following alternatives preserve more of the first response.

* ``CustomWaveletSummationNetwork`` gives :math:`h_j=\sum_i r_{ji}`,
  or 0.9 in this example. The two responses share one readout coefficient
  per output. See the :download:`genetic algorithm regression example
  <../../../examples/wavelet_summation/exam_MhaWnnRegressor.py>`.
* ``CustomWaveletExpansionNetwork`` passes both values through as separate
  columns. Each output learns two independent coefficients for this unit.
  This costs more parameters. See the :download:`pipeline and grid search
  <../../../examples/wavelet_expansion/exam_GdWnnRegressor_sklearn.py>`.

With a linear readout both are additive across features. For interactions
between features, compare them against a product or projection network.

Deep projections
----------------

``CustomWaveletDeepNetwork`` repeats the weighted projection equation
using the previous layer's output as input. Each layer has its own weights,
centers and scales. WaveletML divides each initial projection matrix by the
square root of its input width to limit saturation. A population optimizer
that replaces all parameters also replaces this initialization.

Use ``size_hidden=(5, 4)`` for two layers of different widths. The integer
``5`` means ``(5, 5)`` here. Use ``(5,)`` for one layer. The
:download:`architecture search example <../../../examples/exam_search.py>`
compares deep and shortcut networks on the same folds.

Counting parameters
-------------------

Let :math:`d` be the input dimension, :math:`m` the hidden width and
:math:`q` the number of output units. The last column uses three inputs,
five hidden units and one output. Counts include the output bias.

.. list-table::
   :header-rows: 1

   * - Architecture
     - Trainable parameters
     - Example
   * - Weighted projection
     - :math:`m(d+2)+q(m+1)`
     - 31
   * - Product or summation
     - :math:`2md+q(m+1)`
     - 36
   * - Expansion
     - :math:`2md+q(md+1)`
     - 46
   * - Shortcut
     - :math:`2md+q(m+1+d)`
     - 39
   * - Deep with widths :math:`(m,k)`
     - :math:`m(d+2)+k(m+2)+q(k+1)`
     - 58 for :math:`k=4`

Call ``model.network_.get_weights_size()`` after fitting to check the
actual count. This is the dimension of a full weight search. Compare
:doc:`training` and :doc:`hybrid` to see when the optimizer instead
searches layout indices, masks or discrete hyperparameters.
