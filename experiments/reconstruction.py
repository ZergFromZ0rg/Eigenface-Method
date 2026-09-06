"""Reconstruction experiment.

Produces:
  results/figures/eigenfaces.png          -- mean face + top 16 eigenfaces
  results/figures/reconstructions.png     -- original vs 5/10/20/40/80 PCs
  results/figures/explained_variance.png  -- cumulative explained variance
  results/figures/reconstruction_error.png-- MSE vs k
  results/reconstruction.csv              -- k, cumulative EV, test MSE
"""

import csv

import _bootstrap  # noqa: F401  (sets sys.path)
import numpy as np

from config import RECON_KS, N_TEST, N_TRAIN, N_VAL, SEED
from data import load_olivetti, stratified_split
from eigenfaces import Eigenfaces
from plots import (
    plot_curve,
    plot_eigenfaces,
    plot_explained_variance,
    plot_reconstructions,
)

FIG = _bootstrap.FIGURES_DIR
OUT = _bootstrap.RESULTS_DIR


def main() -> None:
    ds = load_olivetti()
    split = stratified_split(ds, n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST, seed=SEED)

    model = Eigenfaces(n_components=None).fit(split.train.X)
    print(f"fitted {model.max_components} eigenfaces on {len(split.train)} images")

    plot_eigenfaces(model, FIG / "eigenfaces.png", n=16)
    plot_explained_variance(model, FIG / "explained_variance.png")

    # One example face per person for the first few people.
    rng = np.random.default_rng(SEED)
    people = rng.choice(np.unique(split.test.y), size=5, replace=False)
    idx = [int(np.where(split.test.y == p)[0][0]) for p in people]
    plot_reconstructions(
        model, split.test.X[idx], RECON_KS, FIG / "reconstructions.png", n_faces=len(idx)
    )

    ks = [k for k in [1, 2, 5, 10, 20, 40, 60, 80, 120, 160, 200, model.max_components]
          if k <= model.max_components]
    cum_ev = model.cumulative_explained_variance()
    mses = [model.reconstruction_mse(split.test.X, k=k) for k in ks]

    plot_curve(ks, mses, "Number of eigenfaces (k)", "Test reconstruction MSE",
               "Reconstruction error vs. number of eigenfaces",
               FIG / "reconstruction_error.png")

    with open(OUT / "reconstruction.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "cumulative_explained_variance", "test_reconstruction_mse"])
        for k, mse in zip(ks, mses):
            w.writerow([k, f"{cum_ev[k - 1]:.6f}", f"{mse:.8f}"])

    # Monotonicity check the tests also assert.
    assert all(b <= a + 1e-12 for a, b in zip(mses, mses[1:])), "MSE not decreasing"
    print("wrote figures + results/reconstruction.csv")
    for k, ev, mse in zip(ks, cum_ev[np.array(ks) - 1], mses):
        print(f"  k={k:4d}  EV={ev:6.3f}  MSE={mse:.6f}")


if __name__ == "__main__":
    main()
