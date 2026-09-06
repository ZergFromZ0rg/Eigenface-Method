"""PCA two ways: validate the NumPy Eigenfaces implementation against
``sklearn.decomposition.PCA`` on the actual Olivetti training set.

This is the sanity check referenced in the README ("the PCA implementation
was developed directly with NumPy and validated against scikit-learn").

Produces:
  results/sklearn_parity.csv
"""

import csv

import _bootstrap  # noqa: F401
import numpy as np
from sklearn.decomposition import PCA

from config import N_TEST, N_TRAIN, N_VAL, SEED
from data import load_olivetti, stratified_split
from eigenfaces import Eigenfaces

OUT = _bootstrap.RESULTS_DIR
K = 150


def main() -> None:
    ds = load_olivetti()
    split = stratified_split(ds, n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST, seed=SEED)
    X = split.train.X

    mine = Eigenfaces(n_components=K).fit(X)
    ref = PCA(n_components=K, svd_solver="full").fit(X)

    mean_err = float(np.max(np.abs(mine.mean_ - ref.mean_)))
    # Components equal up to a per-component sign flip.
    sign = np.sign(np.sum(mine.components_ * ref.components_, axis=1))
    comp_err = float(np.max(np.abs(mine.components_ * sign[:, None] - ref.components_)))
    dir_align = float(np.min(np.abs(np.sum(mine.components_ * ref.components_, axis=1))))
    evr_err = float(np.max(np.abs(mine.explained_variance_ratio_
                                  - ref.explained_variance_ratio_)))

    Zmine = mine.transform(split.test.X, k=K) * sign[None, :]
    Zref = ref.transform(split.test.X)
    proj_err = float(np.max(np.abs(Zmine - Zref)))

    Rmine = mine.reconstruct(split.test.X, k=K)
    Rref = ref.inverse_transform(ref.transform(split.test.X))
    recon_err = float(np.max(np.abs(Rmine - Rref)))

    rows = [
        ("mean_face_max_abs_diff", mean_err),
        ("component_max_abs_diff_after_sign_align", comp_err),
        ("min_direction_alignment_|cos|", dir_align),
        ("explained_variance_ratio_max_abs_diff", evr_err),
        ("projection_max_abs_diff", proj_err),
        ("reconstruction_max_abs_diff", recon_err),
    ]
    with open(OUT / "sklearn_parity.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        for name, val in rows:
            w.writerow([name, f"{val:.3e}"])

    print(f"NumPy Eigenfaces vs sklearn.PCA  (k={K}, {len(split.train)} train faces)")
    for name, val in rows:
        print(f"  {name:42s} {val:.3e}")
    assert comp_err < 1e-6 and evr_err < 1e-8 and proj_err < 1e-6 and recon_err < 1e-6
    print("PARITY OK — wrote results/sklearn_parity.csv")


if __name__ == "__main__":
    main()
