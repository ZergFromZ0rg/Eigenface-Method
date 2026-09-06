# Eigenfaces: PCA-Based Face Recognition

A classical face-recognition system built around **Eigenfaces**: PCA is used to
learn a low-dimensional basis for facial images, faces are projected onto the
top *k* principal components ("eigenfaces"), and a classifier predicts identity
from that compact representation. The PCA core is implemented directly with
NumPy (only `numpy.linalg.eigh` is borrowed) and validated against
scikit-learn. The project measures the trade-off between **representation size,
information retained, and recognition performance** on the Olivetti faces
dataset (40 people × 10 images, 64×64 grayscale).

## Screenshots

**Confusion matrix** — final model (RBF SVM on 20 eigenfaces), 96.3% test
accuracy, 3 errors on 80 held-out images:

![Confusion matrix](results/figures/confusion_matrix.png)

| Eigenfaces learned by PCA | Reconstruction vs. #components |
|---|---|
| ![Eigenfaces](results/figures/eigenfaces.png) | ![Reconstructions](results/figures/reconstructions.png) |

| Accuracy vs. #components | Cumulative explained variance |
|---|---|
| ![Accuracy](results/figures/accuracy_vs_components.png) | ![Explained variance](results/figures/explained_variance.png) |

## Results

Stratified per-person split: **7 train / 1 validation / 2 test** images per
person (`seed=0`). `k` and classifier hyper-parameters are chosen on the
validation split; the test split is scored once.

### Headline benchmark

| Representation | Classifier | Features | Test accuracy |
|---|---|--:|--:|
| Raw pixels | 1-NN | 4096 | 0.925 |
| Raw pixels | Linear SVM | 4096 | 0.975 |
| Eigenfaces (k=20) | 1-NN | 20 | 0.925 |
| Eigenfaces (k=20) | Logistic Regression | 20 | 0.925 |
| Eigenfaces (k=20) | Linear SVM | 20 | **0.975** |
| Eigenfaces (k=20) | RBF SVM | 20 | 0.963 |

**A 20-dimensional eigenface representation matches raw-pixel recognition while
shrinking the feature space ~205×.** Selected on the validation split alone,
the final model (RBF SVM on 20 eigenfaces) reaches **96.3%** test accuracy
(3 errors on 80 test images).

### Component sweep (1-NN in eigenspace)

| k | Val acc | Test acc | Cumulative EV | Recon. MSE |
|--:|--:|--:|--:|--:|
| 2 | 0.275 | 0.312 | 0.38 | 0.01219 |
| 5 | 0.575 | 0.812 | 0.55 | 0.00895 |
| 10 | 0.850 | 0.875 | 0.66 | 0.00720 |
| 20 | 0.925 | 0.925 | 0.77 | 0.00524 |
| 40 | 0.900 | 0.925 | 0.86 | 0.00374 |
| 80 | 0.900 | 0.950 | 0.93 | 0.00279 |
| 160 | 0.925 | 0.938 | 0.98 | 0.00210 |

Recognition accuracy climbs steeply up to ~20 components, then plateaus around
the raw-pixel baseline: the first ~20 eigenfaces carry essentially all the
identity-discriminating signal. 80% of the pixel variance is captured by
**k=25**, 90% by **k=59**, 95% by **k=104**.

### PCA vs. raw pixels (k=80)

| Classifier | Raw (4096-d) | Eigenfaces (80-d) | Train time (raw → eigen) |
|---|--:|--:|--:|
| Linear SVM | 0.975 | 0.975 | 78 ms → 18 ms |
| RBF SVM | 0.975 | 0.988 | 94 ms → 18 ms |
| 1-NN | 0.925 | 0.950 | — |

Reducing 4096 → 80 dimensions (**51×**) leaves accuracy unchanged or slightly
better and makes training/inference several times faster.

## Eigenfaces

Mean face and the leading eigenfaces learned from the training set:

![Eigenfaces](results/figures/eigenfaces.png)

## Face reconstruction

Each face reconstructed as `μ + Uₖ Uₖᵀ (x − μ)` for increasing `k`:

![Reconstructions](results/figures/reconstructions.png)

![Reconstruction error](results/figures/reconstruction_error.png)
![Explained variance](results/figures/explained_variance.png)

## Recognition performance

![Accuracy vs components](results/figures/accuracy_vs_components.png)

Final-model confusion matrix and its errors:

![Confusion matrix](results/figures/confusion_matrix.png)
![Error examples](results/figures/error_examples.png)

The prediction margin Δ = d₂ − d₁ (distance to the runner-up identity minus
distance to the nearest) separates correct from incorrect 1-NN predictions:
mean Δ ≈ 2.7 when correct vs ≈ 0.5 when wrong.

![Prediction margin](results/figures/prediction_margin.png)

## Method

```
64×64 image  ──►  x ∈ ℝ⁴⁰⁹⁶
                  │
   mean centering │   φ = x − μ,   μ = (1/N) Σ xᵢ
                  ▼
   PCA (NumPy)    │   small Gram matrix  C' = (1/N) Xc Xcᵀ   (N×N, not 4096×4096)
                  │   eigh(C') → v ;  eigenfaces  uᵢ = Xcᵀ vᵢ / ‖·‖
                  ▼
   eigenfaces     │   Uₖ = [u₁ … uₖ]
                  ▼
   projection     │   z = Uₖᵀ (x − μ)          ℝ⁴⁰⁹⁶ → ℝᵏ
                  ▼
   classifier     │   1-NN / logistic reg. / linear SVM / RBF SVM
                  ▼
   identity
```

The "small covariance trick": the 4096×4096 covariance shares its non-zero
eigen-structure with the N×N Gram matrix `Xc Xcᵀ`. If `C' v = λ v` then
`u = Xcᵀ v` is an eigenvector of the full covariance with the same `λ`. We
solve the N×N problem, lift the eigenvectors into image space, and L2-normalise
them. The NumPy implementation is checked against `sklearn.decomposition.PCA`
in `tests/test_pca.py`, and again on the real Olivetti training set by
`experiments/sklearn_parity.py`: components agree to ~7e-14 (after sign
alignment), `explained_variance_ratio_` to ~2e-16, projections and
reconstructions to ~4e-13.

## Experiments

| Script | What it does | Outputs |
|---|---|---|
| `experiments/reconstruction.py` | eigenfaces, reconstructions, explained variance, MSE-vs-k | `figures/eigenfaces.png`, `reconstructions.png`, `explained_variance.png`, `reconstruction_error.png`, `results/reconstruction.csv` |
| `experiments/component_sweep.py` | accuracy / EV / MSE vs `k` for 1-NN, with raw-pixel baseline | `figures/accuracy_vs_components.png` (+2), `results/component_sweep.csv` |
| `experiments/classifier_comparison.py` | raw vs eigenfaces × {1-NN, logreg, linear/RBF SVM}; confusion matrix; margin analysis | `figures/classifier_comparison.png`, `confusion_matrix.png`, `error_examples.png`, `prediction_margin.png`, `results/results.csv` |
| `experiments/pca_vs_raw.py` | accuracy + timing, raw pixels vs 80-d eigenfaces | `figures/pca_vs_raw.png`, `results/pca_vs_raw.csv` |
| `experiments/sklearn_parity.py` | validate the NumPy PCA against `sklearn.decomposition.PCA` on the Olivetti training set | `results/sklearn_parity.csv` |

**Evaluation protocol.** `stratified_split` shuffles each person's 10 images
with a per-person RNG and slices them into train/val/test, so every identity
appears in every partition and no image crosses partitions (leakage is
asserted, and tested). The mean face, eigenfaces, and classifiers are learned
on train only; `k` and hyper-parameters are tuned on validation; test is
touched once. With only 40 validation images the validation estimate is noisy
(±~4%), which is why the validation-selected model (RBF SVM) is not the
single best model on test (Linear SVM) — an honest artefact of a small dataset.

## Reproduction

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# run everything (regenerates results/figures/* and results/*.csv)
cd experiments && python run_all.py

# or individually
python sklearn_parity.py
python reconstruction.py
python component_sweep.py
python classifier_comparison.py
python pca_vs_raw.py

# tests
cd .. && pytest -q
```

The Olivetti dataset is vendored at `data/olivetti_py3.pkz` (scikit-learn's
cache format) so runs are fully offline and deterministic. To fetch a fresh
copy instead, delete that file and call
`load_olivetti(download_if_missing=True)`, or point `EIGENFACES_DATA_HOME` at
another directory.

## Repository layout

```
src/
  data.py         Olivetti loader + leakage-free stratified split
  eigenfaces.py   NumPy PCA / Eigenfaces (fit, transform, reconstruct, MSE, EV)
  classifiers.py  hand-written 1-NN (+ margin diagnostics) and sklearn factory
  evaluation.py   accuracy, confusion matrix, component sweep, benchmarking
  plots.py        matplotlib helpers for every figure
  config.py       seeds, split sizes, k-grid (single source of truth)
experiments/      the four experiment scripts + run_all.py
notebooks/        analysis.ipynb (executed)
tests/            test_pca.py (PCA math, sklearn parity), test_eigenfaces.py (data, leakage, recognition)
results/          figures/ and CSVs (checked in)
```

> `eigenfaces-core/` is a separate, self-contained C++ implementation of the
> same algorithm and is not used by the Python pipeline.

## License

MIT — see [LICENSE](LICENSE).
