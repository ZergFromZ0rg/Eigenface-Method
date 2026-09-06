"""Primary experiment: recognition accuracy vs. number of eigenfaces.

Sweeps k for a 1-NN classifier in eigenspace and records, for each k:
accuracy (validation + test), cumulative explained variance, reconstruction
MSE, and timing.

Produces:
  results/figures/accuracy_vs_components.png
  results/figures/explained_variance_vs_components.png
  results/figures/reconstruction_vs_components.png
  results/component_sweep.csv
"""

import csv

import _bootstrap  # noqa: F401

from classifiers import NearestNeighbor
from config import K_GRID, N_TEST, N_TRAIN, N_VAL, SEED
from data import load_olivetti, stratified_split
from evaluation import accuracy, component_sweep
from plots import plot_curve

FIG = _bootstrap.FIGURES_DIR
OUT = _bootstrap.RESULTS_DIR


def main() -> None:
    ds = load_olivetti()
    split = stratified_split(ds, n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST, seed=SEED)

    # Validation sweep -- used to pick k.
    val_rows = component_sweep(
        split.train, split.val, K_GRID, classifier="1nn", seed=SEED,
        mse_on=split.val,
    )
    # Test sweep -- reported (never used for model selection).
    test_rows = component_sweep(
        split.train, split.test, K_GRID, classifier="1nn", seed=SEED,
        mse_on=split.test,
    )

    best = max(val_rows, key=lambda r: r.accuracy)
    print(f"best k on validation: {best.k} (val acc {best.accuracy:.3f})")

    # Raw-pixel 1-NN baseline (Baseline A) for the accuracy plot.
    raw_nn = NearestNeighbor().fit(split.train.X, split.train.y)
    raw_acc = accuracy(split.test.y, raw_nn.predict(split.test.X))
    print(f"raw-pixel 1-NN baseline: {raw_acc:.3f}")

    ks = [r.k for r in test_rows]
    plot_curve([r.k for r in test_rows], [r.accuracy for r in test_rows],
               "Number of eigenfaces (k)", "Test accuracy (1-NN)",
               "Experiment 1 -- recognition accuracy vs. eigenfaces",
               FIG / "accuracy_vs_components.png", logx=True,
               hline=raw_acc, hline_label=f"raw-pixel 1-NN ({raw_acc:.3f})")
    plot_curve(ks, [r.explained_variance for r in test_rows],
               "Number of eigenfaces (k)", "Cumulative explained variance",
               "Experiment 2 -- explained variance vs. eigenfaces",
               FIG / "explained_variance_vs_components.png", logx=True)
    plot_curve(ks, [r.reconstruction_mse for r in test_rows],
               "Number of eigenfaces (k)", "Reconstruction MSE",
               "Experiment 3 -- reconstruction error vs. eigenfaces",
               FIG / "reconstruction_vs_components.png", logx=True)

    with open(OUT / "component_sweep.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "val_accuracy", "test_accuracy", "explained_variance",
                    "test_reconstruction_mse", "fit_seconds", "predict_seconds"])
        for vr, tr in zip(val_rows, test_rows):
            w.writerow([tr.k, f"{vr.accuracy:.4f}", f"{tr.accuracy:.4f}",
                        f"{tr.explained_variance:.4f}", f"{tr.reconstruction_mse:.8f}",
                        f"{tr.fit_seconds:.4f}", f"{tr.predict_seconds:.5f}"])

    print(f"{'k':>5} {'val':>7} {'test':>7} {'EV':>7} {'MSE':>10}")
    for vr, tr in zip(val_rows, test_rows):
        print(f"{tr.k:>5} {vr.accuracy:>7.3f} {tr.accuracy:>7.3f} "
              f"{tr.explained_variance:>7.3f} {tr.reconstruction_mse:>10.6f}")
    print("wrote figures + results/component_sweep.csv")


if __name__ == "__main__":
    main()
