"""PCA vs. raw pixels: how much do we lose by shrinking 4096 -> k dims?

Trains the same classifier on raw pixels and on a k-dim eigenface
representation, and compares accuracy, feature count, and wall-clock time.

Produces:
  results/pca_vs_raw.csv
  results/figures/pca_vs_raw.png
"""

import csv

import _bootstrap  # noqa: F401

from config import DEFAULT_K, N_TEST, N_TRAIN, N_VAL, SEED
from data import load_olivetti, stratified_split
from eigenfaces import Eigenfaces
from evaluation import benchmark_classifier
from plots import plot_grouped_bars

OUT = _bootstrap.RESULTS_DIR
FIG = _bootstrap.FIGURES_DIR


def main() -> None:
    ds = load_olivetti()
    split = stratified_split(ds, n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST, seed=SEED)
    model = Eigenfaces(n_components=DEFAULT_K).fit(split.train.X)
    k = min(DEFAULT_K, model.max_components)

    results = []
    for clf in ("linear_svm", "rbf_svm", "1nn"):
        raw = benchmark_classifier(split.train, split.test, representation="raw",
                                   classifier=clf, seed=SEED)
        eig = benchmark_classifier(split.train, split.test, representation="eigen",
                                   classifier=clf, eigen_model=model, k=k, seed=SEED)
        results.append((clf, raw, eig))
        ratio = raw.n_features / eig.n_features
        print(f"{clf:>10}: raw {raw.accuracy:.3f} ({raw.n_features}d) vs "
              f"eigen {eig.accuracy:.3f} ({eig.n_features}d)  "
              f"[{ratio:.1f}x fewer features]  "
              f"train {raw.train_seconds*1e3:.1f}ms -> {eig.train_seconds*1e3:.1f}ms")

    with open(OUT / "pca_vs_raw.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["classifier", "representation", "n_features", "test_accuracy",
                    "train_seconds", "inference_seconds"])
        for clf, raw, eig in results:
            for r in (raw, eig):
                w.writerow([clf, r.representation, r.n_features, f"{r.accuracy:.4f}",
                            f"{r.train_seconds:.4f}", f"{r.inference_seconds:.5f}"])

    labels, vals = [], []
    for clf, raw, eig in results:
        labels += [f"{clf}\nraw", f"{clf}\neigen"]
        vals += [raw.accuracy, eig.accuracy]
    plot_grouped_bars(labels, vals, "Test accuracy",
                      f"Raw pixels (4096d) vs. {k} eigenfaces",
                      FIG / "pca_vs_raw.png")
    print("wrote results/pca_vs_raw.csv + figure")


if __name__ == "__main__":
    main()
