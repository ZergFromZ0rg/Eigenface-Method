"""PCA (Eigenfaces) vs. PCA+LDA (Fisherfaces).  [run: python pca_vs_lda.py]

Eigenfaces keep directions of maximum total variance; Fisherfaces keep
directions that maximise between-class / within-class scatter. This script
compares them at matched dimensionality and sweeps the eigenface dimension.

Produces:
  results/figures/fisherfaces.png            -- the leading Fisherfaces
  results/figures/pca_vs_lda.png             -- accuracy vs #dims, both methods
  results/pca_vs_lda.csv
"""

import csv

import _bootstrap  # noqa: F401
import numpy as np

from classifiers import NearestNeighbor
from config import N_TEST, N_TRAIN, N_VAL, SEED
from data import load_olivetti, stratified_split
from eigenfaces import Eigenfaces
from evaluation import accuracy
from fisherfaces import Fisherfaces
import matplotlib.pyplot as plt

from plots import _save

FIG = _bootstrap.FIGURES_DIR
OUT = _bootstrap.RESULTS_DIR


def _plot_fisherfaces(model, path):
    faces = model.fisherface_images(16)
    fig, axes = plt.subplots(4, 4, figsize=(9, 9))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(faces[i], cmap="gray")
        ax.set_title(f"Fisherface {i + 1}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Leading Fisherfaces (PCA -> LDA directions)", fontsize=12)
    _save(fig, path)


def main() -> None:
    ds = load_olivetti()
    split = stratified_split(ds, n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST, seed=SEED)
    tr, te = split.train, split.test
    c = int(ds.y.max()) + 1

    # Fisherfaces: at most c-1 = 39 dims.
    fisher = Fisherfaces().fit(tr.X, tr.y)
    _plot_fisherfaces(fisher, FIG / "fisherfaces.png")

    eig = Eigenfaces(n_components=None).fit(tr.X)

    def nn_acc_eigen(k, **kw):
        clf = NearestNeighbor(metric=kw.pop("metric", "euclidean"))
        clf.fit(eig.transform(tr.X, k=k, **kw), tr.y)
        return accuracy(te.y, clf.predict(eig.transform(te.X, k=k, **kw)))

    def nn_acc_fisher(k):
        clf = NearestNeighbor().fit(fisher.transform(tr.X, k=k), tr.y)
        return accuracy(te.y, clf.predict(fisher.transform(te.X, k=k)))

    dims = [2, 5, 10, 15, 20, 25, 30, 39]
    eig_acc = [nn_acc_eigen(d) for d in dims]
    eigw_acc = [nn_acc_eigen(d, whiten=True, metric="cosine") for d in dims]
    fish_acc = [nn_acc_fisher(d) for d in dims]

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.plot(dims, eig_acc, "o-", label="Eigenfaces + 1-NN (Euclidean)")
    ax.plot(dims, eigw_acc, "s-", label="Eigenfaces + whitened-cosine 1-NN")
    ax.plot(dims, fish_acc, "^-", label="Fisherfaces + 1-NN")
    ax.set_xlabel("Representation dimensionality")
    ax.set_ylabel("Test accuracy")
    ax.set_title("PCA vs. PCA+LDA at matched low dimensionality")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, FIG / "pca_vs_lda.png")

    with open(OUT / "pca_vs_lda.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dims", "eigenfaces_1nn", "eigenfaces_whitened_cosine", "fisherfaces_1nn"])
        for d, a, b, cc in zip(dims, eig_acc, eigw_acc, fish_acc):
            w.writerow([d, f"{a:.4f}", f"{b:.4f}", f"{cc:.4f}"])

    print(f"{'dims':>5} {'eig':>7} {'eig-wc':>7} {'fisher':>7}")
    for d, a, b, cc in zip(dims, eig_acc, eigw_acc, fish_acc):
        print(f"{d:>5} {a:>7.3f} {b:>7.3f} {cc:>7.3f}")
    print(f"\nFisherfaces use exactly c-1 = {c - 1} dims; "
          f"peak eigenface accuracy needs ~{dims[int(np.argmax(eig_acc))]}+ dims.")
    print("wrote results/pca_vs_lda.csv + figures")


if __name__ == "__main__":
    main()
