"""Drop the leading eigenfaces.

The first few eigenfaces mostly capture illumination and coarse shading rather
than identity. This sweeps ``drop_first`` (how many leading components to
discard) while keeping the representation size fixed at ``DROP_TOTAL_K``, and
reports recognition accuracy.

The effect is small relative to the 80-image test split, so accuracy is
measured with repeated stratified k-fold CV and shown with 95% CIs.

Produces:
  results/figures/drop_leading.png
  results/figures/leading_components.png
  results/drop_leading.csv
"""

import csv

import _bootstrap  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from classifiers import NearestNeighbor
from config import CV_REPEATS, CV_SPLITS, DROP_RANGE, DROP_TOTAL_K, SEED
from data import load_olivetti, repeated_stratified_folds, stratified_split
from eigenfaces import Eigenfaces
from evaluation import accuracy
from plots import _save

FIG = _bootstrap.FIGURES_DIR
OUT = _bootstrap.RESULTS_DIR


def main() -> None:
    ds = load_olivetti()
    K = DROP_TOTAL_K
    k_fit = K + max(DROP_RANGE)
    metrics = [("euclidean", False), ("cosine", True)]

    # scores[metric][m] -> list of per-fold accuracies
    scores = {name: {m: [] for m in DROP_RANGE} for name, _ in metrics}
    for train, test in repeated_stratified_folds(
        ds, n_splits=CV_SPLITS, n_repeats=CV_REPEATS, seed=SEED
    ):
        model = Eigenfaces(n_components=k_fit).fit(train.X)
        for name, whiten in metrics:
            for m in DROP_RANGE:
                Ztr = model.transform(train.X, k=K + m, drop_first=m, whiten=whiten)
                Zte = model.transform(test.X, k=K + m, drop_first=m, whiten=whiten)
                nn = NearestNeighbor(metric=name).fit(Ztr, train.y)
                scores[name][m].append(accuracy(test.y, nn.predict(Zte)))

    def summarize(vals):
        a = np.asarray(vals)
        return a.mean(), 1.96 * a.std(ddof=1) / np.sqrt(a.size)

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    csv_rows = []
    for name, _ in metrics:
        means = np.array([summarize(scores[name][m])[0] for m in DROP_RANGE])
        errs = np.array([summarize(scores[name][m])[1] for m in DROP_RANGE])
        label = "1-NN (Euclidean)" if name == "euclidean" else "whitened-cosine 1-NN"
        ax.errorbar(DROP_RANGE, means, yerr=errs, marker="o", capsize=3, label=label)
        for m, mu, e in zip(DROP_RANGE, means, errs):
            csv_rows.append((name, m, mu, e))

    ax.set_xlabel("Number of leading eigenfaces discarded")
    ax.set_ylabel(f"CV accuracy (95% CI), {K} components kept")
    ax.set_title("Discarding the leading (illumination) eigenfaces")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, FIG / "drop_leading.png")

    # Visualise the leading eigenfaces on a fixed split for the writeup.
    ref = Eigenfaces(n_components=6).fit(
        stratified_split(ds, n_train=7, n_val=1, n_test=2, seed=SEED).train.X
    )
    faces = ref.eigenface_images(6)
    fig, axes = plt.subplots(1, 6, figsize=(12, 2.3))
    for i, ax in enumerate(axes):
        ax.imshow(faces[i], cmap="gray")
        ax.set_title(f"Eigenface {i + 1}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Leading eigenfaces -- largely illumination / shading", fontsize=11)
    _save(fig, FIG / "leading_components.png")

    with open(OUT / "drop_leading.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "drop_first", "cv_accuracy", "ci95_halfwidth"])
        for name, m, mu, e in csv_rows:
            w.writerow([name, m, f"{mu:.4f}", f"{e:.4f}"])

    for name, _ in metrics:
        base = summarize(scores[name][0])
        best_m = max(DROP_RANGE, key=lambda m: summarize(scores[name][m])[0])
        best = summarize(scores[name][best_m])
        print(f"{name:10s}: drop 0 -> {base[0]:.3f}±{base[1]:.3f} | "
              f"best drop_first={best_m} -> {best[0]:.3f}±{best[1]:.3f}")
    print("wrote results/drop_leading.csv + figures")


if __name__ == "__main__":
    main()
