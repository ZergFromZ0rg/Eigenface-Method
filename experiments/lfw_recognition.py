"""Closed-set recognition on LFW vs. Olivetti.

Same eigenface pipeline, a much harder dataset: LFW has in-the-wild pose,
expression, lighting and background, and a heavily skewed class distribution.
This sweeps `k` for several classifiers on LFW and lines the numbers up next
to Olivetti.

Requires LFW: run `python scripts/fetch_lfw.py` once (~200 MB, not vendored).

Produces:
  results/figures/lfw_eigenfaces.png
  results/figures/lfw_vs_olivetti.png
  results/lfw_recognition.csv
"""

import csv

import _bootstrap  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from classifiers import NearestNeighbor, build_classifier
from config import LFW_TRAIN_FRAC, SEED
from data import load_lfw, load_olivetti, stratified_fraction_split, stratified_split
from eigenfaces import Eigenfaces
from evaluation import accuracy
from fisherfaces import Fisherfaces
from plots import _save, plot_eigenfaces

FIG = _bootstrap.FIGURES_DIR
OUT = _bootstrap.RESULTS_DIR
KS = [10, 20, 50, 100, 150, 200, 300]


def evaluate(train, test, ks, label):
    eig = Eigenfaces(n_components=max(ks)).fit(train.X, image_shape=train.image_shape)
    rows = {}

    # Raw-pixel baselines (no PCA).
    raw_nn = NearestNeighbor().fit(train.X, train.y)
    rows["raw_1nn"] = accuracy(test.y, raw_nn.predict(test.X))
    raw_svm = build_classifier("linear_svm", seed=SEED).fit(train.X, train.y)
    rows["raw_linear_svm"] = accuracy(test.y, raw_svm.predict(test.X))
    print(f"  [{label}] raw 1-NN {rows['raw_1nn']:.3f}  "
          f"raw linSVM {rows['raw_linear_svm']:.3f}")

    for name in ["1nn_euclid", "1nn_wcos", "linear_svm"]:
        accs = []
        for k in ks:
            k = min(k, eig.max_components)
            whiten = name == "1nn_wcos"
            Ztr = eig.transform(train.X, k=k, whiten=whiten)
            Zte = eig.transform(test.X, k=k, whiten=whiten)
            if name == "linear_svm":
                clf = build_classifier("linear_svm", seed=SEED)
            else:
                clf = NearestNeighbor("cosine" if whiten else "euclidean")
            clf.fit(Ztr, train.y)
            accs.append(accuracy(test.y, clf.predict(Zte)))
        rows[name] = accs
        print(f"  [{label}] {name:12s} " + " ".join(f"{a:.3f}" for a in accs))

    fish = Fisherfaces().fit(train.X, train.y, image_shape=train.image_shape)
    nn = NearestNeighbor().fit(fish.transform(train.X), train.y)
    rows["fisherfaces_1nn"] = accuracy(test.y, nn.predict(fish.transform(test.X)))
    print(f"  [{label}] fisherfaces  {rows['fisherfaces_1nn']:.3f} "
          f"({fish.components_.shape[0]} dims)")
    return eig, rows


def main() -> None:
    try:
        lfw = load_lfw()
    except Exception as exc:  # noqa: BLE001
        print(f"[LFW not available: {exc}]\nRun `python scripts/fetch_lfw.py` once "
              f"(~200 MB, not vendored).")
        return
    print(f"LFW: {lfw.X.shape[0]} images, {lfw.n_classes} identities, "
          f"{lfw.image_shape[0]}x{lfw.image_shape[1]} px, "
          f"class counts {np.bincount(lfw.y).min()}–{np.bincount(lfw.y).max()}")
    lfw_tr, lfw_te = stratified_fraction_split(lfw, train_frac=LFW_TRAIN_FRAC, seed=SEED)

    ol = load_olivetti()
    ol_s = stratified_split(ol, n_train=7, n_val=1, n_test=2, seed=SEED)

    eig_lfw, lfw_rows = evaluate(lfw_tr, lfw_te, KS, "LFW")
    _, ol_rows = evaluate(ol_s.train, ol_s.test, KS, "Olivetti")

    plot_eigenfaces(eig_lfw, FIG / "lfw_eigenfaces.png", n=16)

    fig, ax = plt.subplots(figsize=(7, 4.4))
    for rows, ls, tag in [(ol_rows, "-", "Olivetti"), (lfw_rows, "--", "LFW")]:
        ax.plot(KS, rows["1nn_wcos"], ls + "o", label=f"{tag}: eigen + whitened cosine")
        ax.plot(KS, rows["linear_svm"], ls + "s", label=f"{tag}: eigen + linear SVM")
    ax.set_xlabel("Number of eigenfaces (k)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Same pipeline, two datasets: Olivetti vs. LFW")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, FIG / "lfw_vs_olivetti.png")

    with open(OUT / "lfw_recognition.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "method", "k", "accuracy"])
        for tag, rows in [("olivetti", ol_rows), ("lfw", lfw_rows)]:
            for name in ["1nn_euclid", "1nn_wcos", "linear_svm"]:
                for k, a in zip(KS, rows[name]):
                    w.writerow([tag, name, k, f"{a:.4f}"])
            for name in ["raw_1nn", "raw_linear_svm", "fisherfaces_1nn"]:
                w.writerow([tag, name, "", f"{rows[name]:.4f}"])

    best_lfw = max(max(lfw_rows["1nn_wcos"]), max(lfw_rows["linear_svm"]),
                   lfw_rows["fisherfaces_1nn"])
    best_ol = max(max(ol_rows["1nn_wcos"]), max(ol_rows["linear_svm"]),
                  ol_rows["fisherfaces_1nn"])
    print(f"\nbest eigenface-pipeline accuracy: Olivetti {best_ol:.3f}  vs  LFW {best_lfw:.3f}")
    print("wrote results/lfw_recognition.csv + figures")


if __name__ == "__main__":
    main()
