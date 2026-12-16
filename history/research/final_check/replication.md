# Choosing the number of features from single-peer ridge gains

[Manuscript](paper/minpi-lowdim/final/main.pdf) · [Results](paper/minpi-lowdim/final/results.csv) · [Selector](research/final_check/selector.py) · [Proof](research/final_check/lean/README.md)

The paper uses one selector, `research.final_check.selector.chosen`. Run the commands below from the directory containing this README after extracting the archive. Use a writable location for the compiled libraries. The source files retain their paths in the research checkout.

## Check the published measurements

The package includes 426 development configurations and 24 additional configurations. The six reported methods give 2,700 results and 16,200 timing observations. The checks read local files only. Use Python with assertions enabled.

```sh
python paper/minpi-lowdim/final/verify.py
python paper/minpi-lowdim/final/simulations.py
```

The first script recalculates the two process medians per result, the score losses, the success flags and the counts after removing repeated inputs. The second generates the 64 Gaussian problems and checks their input bytes. The two panels contain 332 and 20 distinct tuples of training features, training targets, test features and test targets. A seed can change the selection even when those four arrays are fixed.

## Compile the selector and refit 402 results offline

Use a C11 compiler available as `gcc` or `cc`. The published run used 64-bit Python 3.13.9 with NumPy 2.4.6, SciPy 1.18.0, scikit-learn 1.9.0, pandas 3.0.3 and threadpoolctl 3.6.0. Figures use Matplotlib 3.11.0. Compiler flags are in `research/lowdim/build_native.py`. Different compilers or numerical libraries can affect bytewise checks.

```sh
python -m research.lowdim.build_native
python -m research.final_check.replay_simulations
```

The second command compiles the remaining kernels as needed. It selects features, refits all six methods on 64 simulated problems and three Iris splits and verifies each width, set of columns, prediction, decision value where applicable, and score. Iris comes with scikit-learn. No model weights, raw datasets or compiled libraries are distributed. The replay makes no new timing claims.

For a new problem call the following function with finite numeric training features and a one-dimensional response. Use `task="regression"` for a continuous response. Fit any imputation on the training rows only.

```python
from research.final_check.selector import chosen
columns, details = chosen(X_train, y_train, task="classification", seed=1129)
X_fit, X_eval = X_train[:, columns], X_test[:, columns]
```

## Rebuild tables and figures

These commands regenerate the summaries in place. Run them on a working copy. The original files have hashes in `SHA256SUMS.txt`. To typeset, change to `paper/minpi-lowdim/final` and run `xelatex main.tex` three times.

```sh
python -m research.final_check.summarize research/final_check/validated
python -m research.final_check.summarize research/final_check/confirmation --aux
python -m paper.minpi-lowdim.final.export
python paper/minpi-lowdim/final/verify.py
python paper/minpi-lowdim/final/figures.py
```

The two archives under `research/final_check` preserve the full seven-method schedule. The internal reference `previous` had 249 and 11 joint successes. It differs in its width calculation and handling of near ties. See the [data dictionary](paper/minpi-lowdim/final/README.md) for the six reported methods. The packaged protocol files omit local library paths and process IDs. Raw timing values and the checksums of the paired and timing records are unchanged.

## What needs the full research checkout

The [replay receipt](research/final_check/replay_receipt.json) records a separate offline check of all 2,700 published results with the original data. This check reuses the original estimators and scoring routines. Its elapsed time measures verification work. To retrain the other 383 configurations, the original task loaders and data archives are required. The scripts `benchmark.py`, `independent.py` and `replay_predictions.py` document that procedure for use in the full thesis checkout.

The [Lean instructions](research/final_check/lean/README.md) identify the local Lean 4.36.0 and Mathlib requirements. The formalization covers the width inequalities and sharpness under exact arithmetic for normalized weights. See the paper for the remaining proofs.
