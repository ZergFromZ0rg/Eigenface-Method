# Eigenfaces: PCA-Based Face Recognition

A classical face-recognition system built around **Eigenfaces**: PCA is used to
learn a low-dimensional basis for facial images, faces are projected onto the
top *k* principal components ("eigenfaces"), and a classifier predicts identity
from that compact representation. The PCA core is implemented directly with
NumPy (only `numpy.linalg.eigh` is borrowed) and validated against
scikit-learn. The project measures the trade-off between **representation size,
information retained, and recognition performance** on the Olivetti faces
dataset (40 people × 10 images, 64×64 grayscale), then extends the classical
method with Fisherfaces (PCA→LDA), whitened-cosine matching, open-set
rejection, 1:1 verification (EER), and a stress test on Labeled Faces in the
Wild — all evaluated with repeated cross-validation.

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

| Cross-validated accuracy (95% CI) | Eigenfaces vs. Fisherfaces (PCA→LDA) |
|---|---|
| ![Repeated CV](results/figures/repeated_cv.png) | ![PCA vs LDA](results/figures/pca_vs_lda.png) |

| Open-set recognition (reject unknown identities) | Dropping the leading (illumination) eigenfaces |
|---|---|
| ![Open-set ROC](results/figures/open_set_roc.png) | ![Drop leading](results/figures/drop_leading.png) |

| Verification EER — Olivetti vs. LFW | Recognition vs. probe misalignment |
|---|---|
| ![Verification ROC](results/figures/verification_roc.png) | ![Alignment ablation](results/figures/alignment_ablation.png) |

| Eigenfaces learned from LFW (in-the-wild) | Same pipeline: Olivetti vs. LFW |
|---|---|
| ![LFW eigenfaces](results/figures/lfw_eigenfaces.png) | ![LFW vs Olivetti](results/figures/lfw_vs_olivetti.png) |

## Results

Stratified per-person split: **7 train / 1 validation / 2 test** images per
person (`seed=0`). `k` and classifier hyper-parameters are chosen on the
validation split; the test split is scored once.

### Headline numbers

1-NN in the projected space, unless noted. Identification numbers are the best
over a `k` sweep; verification fits the model on identities disjoint from the
evaluation pairs.

| Task | Dataset | Metric | Raw pixels | Eigenfaces | Eigenfaces + whitened cosine | Fisherfaces |
|---|---|---|--:|--:|--:|--:|
| Identification (closed-set) | Olivetti | accuracy ↑ | 0.925 | 0.938 | 0.963 | **0.975** |
| Identification (closed-set) | LFW | accuracy ↑ | 0.285 | 0.292 | **0.525** | 0.205 |
| Verification (1:1) | Olivetti | EER ↓ | 0.198 | 0.198 | 0.122 | **0.096** |
| Verification (1:1) | LFW | EER ↓ | 0.428 | 0.429 | **0.366** | 0.435 |

With a **linear SVM** instead of 1-NN, identification reaches **0.975** on
Olivetti (k=20; raw-pixel SVM also 0.975 at 205× the features) and **0.576** on
LFW (k≈100). Cross-validated over 100 folds on Olivetti: eigenfaces +
whitened-cosine **0.955 ± 0.005**, fisherfaces **0.971 ± 0.004**, plain
eigenfaces + 1-NN **0.933 ± 0.006**. Full detail below and in
[`results/`](results/).

### Olivetti identification — classifier sweep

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

## Extensions

### Cross-validated results (error bars)

The single 7/1/2 split gives point estimates with no uncertainty. Repeated
stratified **5-fold CV × 20 repeats** (100 folds/method) tightens this:

| Method | CV accuracy (95% CI) |
|---|--:|
| eigenfaces (k=20) + 1-NN | 0.933 ± 0.006 |
| raw pixels + 1-NN | 0.938 ± 0.005 |
| eigenfaces (k=20) + **whitened cosine** 1-NN | 0.955 ± 0.005 |
| eigenfaces (k=150) + RBF SVM | 0.967 ± 0.003 |
| eigenfaces (k=150) + linear SVM | 0.967 ± 0.003 |
| raw pixels + linear SVM | 0.970 ± 0.004 |
| **fisherfaces (39) + 1-NN** | **0.971 ± 0.004** |

![Repeated CV](results/figures/repeated_cv.png)

The plain eigenface 1-NN really is the weakest option (CI clears of every
other), and Fisherfaces with a trivial 1-NN matches a tuned SVM.

### Fisherfaces — PCA → LDA

Eigenfaces maximise *total* variance; **Fisherfaces** (PCA to `N−c` dims, then
LDA) maximise *between-class / within-class* scatter and yield at most `c−1 =
39` discriminant axes. The NumPy LDA spans the same subspace as scikit-learn's
`LinearDiscriminantAnalysis` (max principal angle < 1e-6).

![PCA vs LDA](results/figures/pca_vs_lda.png)

| Dims | Eigenfaces + 1-NN | Eigenfaces + whitened cosine | Fisherfaces + 1-NN |
|--:|--:|--:|--:|
| 10 | 0.875 | 0.912 | 0.875 |
| 20 | 0.925 | 0.963 | 0.963 |
| 39 | 0.925 | 0.950 | **0.975** |

Fisherfaces reach the plain-eigenface plateau in ~half the dimensions and edge
ahead at the top end. The learned directions look like difference-of-faces
templates rather than the smooth global shading of eigenfaces:

![Fisherfaces](results/figures/fisherfaces.png)

### Whitened-cosine distance

Scaling each projection by `1/√λᵢ` (whitening) and switching 1-NN to cosine
distance is the classic strong Eigenfaces baseline: **0.955 ± 0.005** vs
**0.933 ± 0.006** for plain Euclidean 1-NN at k=20 — a real gain from a
one-line change, and it closes most of the gap to the SVMs.

### Dropping the leading eigenfaces

The first few eigenfaces mostly encode illumination (see the mean-face grid
above). Discarding them while holding the representation size fixed:

![Drop leading](results/figures/drop_leading.png)

For plain Euclidean 1-NN, dropping the first ~2 components gives a small bump
(0.940 → 0.950), then accuracy falls steadily as identity information goes with
them. Whitened-cosine is nearly flat over the first few — whitening already
suppresses those high-variance directions, so removing them by hand is largely
redundant.

### Open-set recognition (reject unknown identities)

Closed-set recognition forces every probe onto a gallery identity. Here 30
identities are enrolled and the other 10 are **unknown probes that must be
rejected**. Each probe gets a novelty score; accept when it is below a
threshold; trace detection-and-identification rate (DIR) against false-alarm
rate (FAR).

![Open-set ROC](results/figures/open_set_roc.png)

| Score | ROC AUC | DIR @ FAR=0.10 |
|---|--:|--:|
| NN distance, whitened cosine | 0.93 | 0.88 |
| NN distance, Euclidean | 0.89 | 0.78 |
| DFFS (reconstruction residual) | 0.70 | 0.36 |

Distance to the nearest gallery identity in whitened eigenspace is a good
open-set score. Distance *from face space* (DFFS) alone is weak here — every
probe is a real, well-aligned Olivetti face, so the residual norm barely
distinguishes enrolled from unenrolled people; DFFS is better suited to
rejecting non-faces.

## Scaling up: LFW, verification, alignment

The Olivetti results above sit at 93–100% because the data is small, frontal,
and pre-aligned. These experiments probe what happens when those assumptions
break.

### Labeled Faces in the Wild

`experiments/lfw_recognition.py` runs the *identical* pipeline on
[LFW](http://vis-www.cs.umass.edu/lfw/) (`fetch_lfw_people`, 3023 images, 62
identities, in-the-wild pose/lighting/background, class counts 20–530). LFW is
**not vendored** (~200 MB) — run `python scripts/fetch_lfw.py` once.

![LFW vs Olivetti](results/figures/lfw_vs_olivetti.png)

| Dataset | Best eigenface-pipeline accuracy |
|---|--:|
| Olivetti (7-train / 2-test per person) | ~1.00 |
| LFW (60% / 40% per identity) | **0.58** (eigenfaces k≈100 + linear SVM) |

Same code, same math — a 40-point drop. The LFW eigenfaces carry visibly more
lighting and background structure:

![LFW eigenfaces](results/figures/lfw_eigenfaces.png)

### Verification (1:1) and equal error rate

`experiments/verification_eer.py`. The model is fit on one set of identities
and evaluated on **genuine/impostor pairs from a disjoint set of identities**
(standard open-set verification). Score = cosine or −L2 in the projected
space; report **EER** (threshold where false-accept = false-reject), ROC AUC,
and TAR at FAR = 1%.

![Verification ROC](results/figures/verification_roc.png)

| Method | Olivetti EER | LFW EER |
|---|--:|--:|
| raw pixels (−L2) | 0.198 | 0.428 |
| eigenfaces (−L2) | 0.198 | 0.429 |
| eigenfaces + whitened cosine | 0.122 | 0.366 |
| fisherfaces + cosine | **0.096** | 0.435 |

Whitened cosine roughly halves the Olivetti EER. On LFW every classical method
is near-useless (EER ≥ 0.37) — and Fisherfaces, which won on Olivetti, is the
*worst* here: its discriminants are tuned to the fit identities and do not
transfer to unseen people under wild variation.

### Alignment ablation

`experiments/alignment_ablation.py` keeps the gallery clean and perturbs each
**probe** image with increasing magnitude.

![Perturbation examples](results/figures/perturbation_examples.png)
![Alignment ablation](results/figures/alignment_ablation.png)

| Probe perturbation | raw 1-NN | eigen 1-NN | eigen whitened-cosine | fisherfaces 1-NN |
|---|--:|--:|--:|--:|
| none | 0.925 | 0.938 | 0.963 | 0.975 |
| translate 3 px | 0.875 | 0.863 | 0.825 | 0.725 |
| translate 8 px | 0.338 | 0.363 | 0.288 | 0.225 |
| rotate 20° | 0.400 | 0.438 | 0.163 | 0.138 |
| occlude 15% area | 0.363 | 0.363 | 0.350 | 0.163 |

A **3-pixel** shift (5% of the image width) already costs 5–25 points; 8 px
roughly halves accuracy. The more discriminative representations degrade
*faster* — Fisherfaces and whitened-cosine trade robustness for low-dimensional
accuracy. This is why real face-recognition pipelines put a landmark-based
alignment step before PCA/embedding.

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
| `experiments/pca_vs_lda.py` | Eigenfaces vs. Fisherfaces (PCA→LDA) at matched dimensionality | `figures/pca_vs_lda.png`, `fisherfaces.png`, `results/pca_vs_lda.csv` |
| `experiments/drop_leading.py` | discard the leading (illumination) eigenfaces; CV accuracy vs. `drop_first` | `figures/drop_leading.png`, `leading_components.png`, `results/drop_leading.csv` |
| `experiments/open_set.py` | open-set recognition; DIR-vs-FAR for whitened-cosine / Euclidean / DFFS scores | `figures/open_set_roc.png`, `open_set_scores.png`, `results/open_set.csv` |
| `experiments/repeated_cv.py` | repeated stratified k-fold CV with 95% CIs for every method | `figures/repeated_cv.png`, `results/repeated_cv.csv` |
| `experiments/verification_eer.py` | 1:1 verification, EER / ROC / DET on Olivetti + LFW (identity-disjoint) | `figures/verification_roc.png`, `verification_det.png`, `results/verification.csv` |
| `experiments/alignment_ablation.py` | recognition vs. probe translation / rotation / scale / occlusion | `figures/alignment_ablation.png`, `perturbation_examples.png`, `results/alignment_ablation.csv` |
| `experiments/lfw_recognition.py` | same pipeline on LFW vs. Olivetti (needs `scripts/fetch_lfw.py`) | `figures/lfw_vs_olivetti.png`, `lfw_eigenfaces.png`, `results/lfw_recognition.csv` |

**Evaluation protocol.** `stratified_split` shuffles each person's 10 images
with a per-person RNG and slices them into train/val/test, so every identity
appears in every partition and no image crosses partitions (leakage is
asserted, and tested). The mean face, eigenfaces, and classifiers are learned
on train only; `k` and hyper-parameters are tuned on validation; test is
touched once. With only 40 validation images the validation estimate is noisy
(±~4%), which is why the validation-selected model (RBF SVM) is not the
single best model on test (Linear SVM) — an honest artefact of a small dataset.
`experiments/repeated_cv.py` replaces these point estimates with 100-fold CV
means and 95% CIs; `data.repeated_stratified_folds` keeps the same
no-leakage guarantee per fold.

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
python pca_vs_lda.py
python drop_leading.py
python open_set.py
python repeated_cv.py
python verification_eer.py
python alignment_ablation.py

# LFW experiments (optional, ~200 MB one-time download)
python ../scripts/fetch_lfw.py
python lfw_recognition.py

# tests
cd .. && pytest -q
```

The Olivetti dataset is vendored at `data/olivetti_py3.pkz` (scikit-learn's
cache format) so runs are fully offline and deterministic. To fetch a fresh
copy instead, delete that file and call
`load_olivetti(download_if_missing=True)`, or point `EIGENFACES_DATA_HOME` at
another directory. **LFW is not vendored** — `scripts/fetch_lfw.py` downloads
it into `~/scikit_learn_data/` once; the LFW experiments skip themselves if it
is absent.

## Repository layout

```
src/
  data.py         Olivetti + LFW loaders; stratified / repeated-CV / open-set / subject-disjoint splits (leakage-free)
  eigenfaces.py   NumPy PCA / Eigenfaces (fit, transform w/ whiten & drop_first, reconstruct, MSE, EV, DFFS); shape-aware
  fisherfaces.py  PCA -> LDA (NumPy generalised eigenproblem), validated vs sklearn LDA
  classifiers.py  hand-written 1-NN (Euclidean / cosine, margin diagnostics) and sklearn factory
  verification.py 1:1 pair sampling, cosine / -L2 scores, EER + ROC AUC + TAR@FAR
  perturb.py      translation / rotation / scale / occlusion / noise for the alignment ablation
  evaluation.py   accuracy, confusion matrix, component sweep, benchmarking, repeated CV, open-set curves
  plots.py        matplotlib helpers for every figure
  config.py       seeds, splits, k-grids, CV / drop / open-set / verify / LFW / align settings
experiments/      twelve experiment scripts + run_all.py
scripts/          fetch_lfw.py (one-time LFW download)
notebooks/        analysis.ipynb (executed)
tests/            test_pca.py, test_eigenfaces.py, test_extensions.py, test_scaleup.py  (63 tests)
results/          figures/ and CSVs (checked in)
```

> `eigenfaces-core/` is a separate, self-contained C++ implementation of the
> same algorithm and is not used by the Python pipeline.

## License

MIT — see [LICENSE](LICENSE).
