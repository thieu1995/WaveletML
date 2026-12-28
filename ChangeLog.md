# Changelog

## [1.0.0] – 2026-12-28

### 🧠 Networks and model selection

- Added `PrunedWnnClassifier` and `PrunedWnnRegressor` for full-batch warm-up, evolutionary
  hidden-unit selection and compact fine-tuning. See [the pruning example](examples/exam_pruned.py).

- Added `MemeticWnnClassifier` and `MemeticWnnRegressor` for joint layout and weight search,
  local SGD, a parameter-count penalty and final fine-tuning. See [the example](examples/exam_memetic.py).

- Added `HybridWnnClassifier` and `HybridWnnRegressor` for MEALPY weight initialization followed
  by PyTorch fine-tuning. The two stages share a training split. See [the hybrid guide](docs/source/pages/hybrid.rst).

- Added `CustomWaveletShortcutNetwork`, a product wavelet model with a direct linear input path.
  The readout applies the output activation once, after summing both paths.
- Added `CustomWaveletDeepNetwork`. An integer width builds two hidden layers.
  A sequence such as `(16, 8, 4)` sets the width and depth explicitly.
- Both networks support GD and MEALPY training for classification and regression.
  Use `wnn_type` with a class or a class name. Unknown names now raise an error.
- Added `MhaWnnSearchCV` for discrete architecture and hyperparameter search. It supports
  pipelines, conditional grids, one sklearn scorer, cached candidate evaluations, parallel
  folds, optional refitting, `best_params_`, `cv_results_` and `search_history_`.
  See [the search example](examples/exam_search.py) and [training guide](docs/source/pages/training.rst).

### 🔄 Migration from 0.2.0

- Requires Python 3.8+, scikit-learn 1.3.2+, MEALPY 3.1.0+ and PerMetrics 2.2.0+.
  Removed the old NumPy upper bound and aligned minimum NumPy and SciPy versions with PerMetrics.
- Binary `predict_proba` returns shape `(n, 2)`. Use column 1 for the positive probability.
  Multiclass outputs are normalized. Predictions map back to the original labels, including strings.
  Use `act_output=None` for classification. Probability conversion takes place after inference.
- Regressors fitted to a vector return a vector. Column and multi-output targets retain their rank.
  Regression uses double precision on CPU and CUDA. MPS networks use single precision.
- Use `network_`, `optimizer_` and `loss_train_` for fitted state. Earlier names remain available
  on newly fitted models. Retrain models when moving between releases.
- Estimator configuration is validated during fit. The GD parameters `wnn_type` and `callbacks`
  are explicit, so sklearn cloning and grid searches preserve them.
- `DataTransformer` expects a 2D feature matrix. Use `Data.scale` for 1D data.
  `split_train_test(inplace=False)` returns four arrays without modifying stored partitions.
  One-row inputs keep their feature axis. Yeo-Johnson now transforms negative inputs correctly.
  Power-transform parameters are estimated per feature on every fit.
- Corrected Haar to have positive and negative lobes. `db1` is an alias.
  Removed unimplemented wavelet names and incompatible output activations from the advertised lists.
  Near-zero dilations are protected against division by zero.

### 🎯 Training and evaluation

- MEALPY defaults to OriginalDE with AS or MSE. Fitness evaluation isolates parallel candidate
  weights and validates bounds. Optimizer instances, termination settings and callbacks are copied per fit.
- Seeded initialization preserves the caller's CPU RNG state. An independent generator shuffles
  minibatches. Repeated fits reset training history, validation history and early stopping.
  Epoch losses are weighted by batch size. The validation split uses training rows only.
- PerMetrics 2.2.0 exposes 55 regression and 28 classification objectives with defined directions
  after excluding elementwise errors. Probability-based metrics use class probabilities in
  `scores` and MEALPY objectives. Multiclass label metrics use weighted averaging where applicable.
  The sklearn scorer helper negates minimization objectives.
- Fixed prediction on non-contiguous expansion tensors and multi-output CSV export.

### 🧪 Validation and documentation

- Expanded tests for Pipeline, GridSearchCV, cross-validation, feature names, model persistence,
  repeated fits and seeded OriginalDE runs in single, swarm, thread and process modes.
  Run `python -m tests.check_sklearn` for the longer sklearn conformance checks.
- Updated classification examples to stratify splits and corrected the multiclass product
  example to train with MEALPY. Added fold-local scaling to the sklearn examples.
- Added version navigation and isolated Sphinx builds from the 0.1.0 and 0.2.0 Git snapshots.
  Fixed the DOI and package links. HTML builds check local files and fragments in CI.
- GitHub Actions covers Python 3.8–3.14 on main, development branches and pull requests.
  It builds a wheel from the source distribution, checks package metadata and uploads HTML
  documentation. A stable version tag on main must match the built distributions. After tests,
  Actions creates a GitHub Release with both packages and publishes them to TestPyPI and PyPI.
- Documented six [network architectures](docs/source/pages/networks.rst), their parameter
  counts, wavelet functions, scientific sources and differences from the published methods.
  Added tests for the six parameter counts and repaired archived workflow badge links.
- Explained the training choices and research background in all 32 example scripts.
  Regression examples report errors in the original target units. The callback example
  restores the best validation checkpoint. CI runs all examples and the three Python blocks
  in the README with `python -m tests.run_examples`.

## [0.2.0] – Major Update

### 🔧 Enhancements

* Improved `setup.py` for more robust and maintainable package management.
* Upgraded `mealpy` dependency to **v3.0.2** for better performance and compatibility.
* Updated GitHub Actions workflows for testing and publishing.

### 🧠 Core Module Updates

* Enhanced `BaseMhaWnnModel`:
  * Added support for additional parameters in the `__init__()` method.
  
* Refactored:
  * `data_preparer` and `data_scaler` modules with improved docstrings and minor internal adjustments.

### 📚 Documentation & Testing

* Updated example scripts for clarity and consistency.
* Improved unit tests across modules.
* Revised and expanded documentation.



## [0.1.0] - Initial Release

### 📁 Project Structure
- Added essential project files: `CODE_OF_CONDUCT.md`, `MANIFEST.in`, `LICENSE`, `CITATION.cff`, and `requirements.txt`
- Added structured layout for `examples/`, `tests/`, and `docs/` (documentation site)

### 🧰 Helpers Module
- Added `helpers` package:
  - `verifier`: input and parameter validation
  - `evaluator`: evaluation metrics
  - `data_scaler`: feature normalization
  - `data_preparer`: dataset scaling and splitting
  - `callbacks`: custom callback functionality
  - `wavelet_funcs`: wavelet function definitions and management
  - `wavelet_layers`: PyTorch-based wavelet layer implementations

### 🧠 Models Package
- Added `models` package:
  - `base_model.py`: defines `BaseModel` for consistent design and logic reuse
  - `custom_wnn`: custom wavelet neural network implementations (4 types)
  - `gd_wnn`: fully gradient-descent-based WNNs:
    - `GdWnnClassifier`: for classification tasks
    - `GdWnnRegressor`: for regression tasks
  - `mha_wnn`: fully metaheuristic-optimized WNNs:
    - `MhaWnnClassifier`: for classification
    - `MhaWnnRegressor`: for regression
