"""Face verification (1:1): equal error rate on Olivetti and LFW.

Model (PCA / LDA) is learned on one set of identities; genuine/impostor pairs
are drawn from a *disjoint* set of identities the model has never seen (the
standard open-set verification protocol). We report EER, ROC AUC and TAR at a
fixed FAR, and draw ROC + DET curves.

Produces:
  results/figures/verification_roc.png
  results/figures/verification_det.png
  results/verification.csv
"""

import csv

import _bootstrap  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from config import SEED, VERIFY_FRAC_FIT, VERIFY_K, VERIFY_N_PAIRS
from data import load_lfw, load_olivetti, subject_disjoint_split
from eigenfaces import Eigenfaces
from fisherfaces import Fisherfaces
from plots import _save
from verification import (
    cosine_scores,
    make_verification_pairs,
    negative_euclidean_scores,
    verification_metrics,
)

FIG = _bootstrap.FIGURES_DIR
OUT = _bootstrap.RESULTS_DIR


def methods_for(fit, ev, k):
    """Yield (name, scores, is_genuine) for each verification method."""
    a, b, g = make_verification_pairs(ev.y, n_pairs=VERIFY_N_PAIRS, seed=SEED)
    k = min(k, fit.X.shape[0] - fit.n_classes - 1)

    yield "raw pixels (−L2)", negative_euclidean_scores(ev.X, a, b), g

    eig = Eigenfaces(n_components=k).fit(fit.X, image_shape=fit.image_shape)
    Z = eig.transform(ev.X, k=k)
    yield f"eigenfaces({k}) (−L2)", negative_euclidean_scores(Z, a, b), g
    Zw = eig.transform(ev.X, k=k, whiten=True)
    yield f"eigenfaces({k}) whitened cosine", cosine_scores(Zw, a, b), g

    fish = Fisherfaces().fit(fit.X, fit.y, image_shape=fit.image_shape)
    Zf = fish.transform(ev.X)
    yield f"fisherfaces({Zf.shape[1]}) cosine", cosine_scores(Zf, a, b), g


def run_dataset(name, dataset, k):
    fit, ev = subject_disjoint_split(dataset, frac_fit=VERIFY_FRAC_FIT, seed=SEED)
    print(f"\n{name}: fit on {fit.n_classes} ids ({len(fit)} imgs), "
          f"verify on {ev.n_classes} disjoint ids ({len(ev)} imgs)")
    rows = []
    for mname, scores, g in methods_for(fit, ev, k):
        r = verification_metrics(scores, g)
        rows.append((mname, r))
        print(f"  {mname:34s} EER={r.eer:.3f}  AUC={r.auc:.3f}  "
              f"TAR@FAR=0.01 {r.tar_at_far(0.01):.3f}")
    return rows


def main() -> None:
    datasets = [("Olivetti", load_olivetti(), VERIFY_K)]
    try:
        datasets.append(("LFW", load_lfw(), VERIFY_K))
    except Exception as exc:  # noqa: BLE001
        print(f"[skip LFW: {exc}; run `python scripts/fetch_lfw.py`]")

    all_rows = {name: run_dataset(name, ds, k) for name, ds, k in datasets}

    # ROC + DET, one subplot column per dataset.
    n = len(all_rows)
    fig_roc, ax_roc = plt.subplots(1, n, figsize=(5.6 * n, 4.4), squeeze=False)
    fig_det, ax_det = plt.subplots(1, n, figsize=(5.6 * n, 4.4), squeeze=False)
    for j, (dname, rows) in enumerate(all_rows.items()):
        for mname, r in rows:
            o = np.argsort(r.far)
            ax_roc[0, j].plot(r.far[o], r.tar[o], label=f"{mname} (EER {r.eer:.2f})")
            frr = 1 - r.tar
            ax_det[0, j].plot(r.far[o], frr[o], label=f"{mname} (EER {r.eer:.2f})")
        ax_roc[0, j].plot([0, 1], [0, 1], "k:", lw=0.8)
        ax_roc[0, j].set(title=f"{dname} — ROC", xlabel="FAR (impostor accepted)",
                         ylabel="TAR (genuine accepted)")
        ax_det[0, j].plot([0, 1], [1, 0], "k:", lw=0.8)
        ax_det[0, j].set(title=f"{dname} — DET", xlabel="FAR", ylabel="FRR",
                         xscale="log", yscale="log")
        for ax in (ax_roc[0, j], ax_det[0, j]):
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    _save(fig_roc, FIG / "verification_roc.png")
    _save(fig_det, FIG / "verification_det.png")

    with open(OUT / "verification.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "method", "eer", "roc_auc", "tar_at_far_0.01"])
        for dname, rows in all_rows.items():
            for mname, r in rows:
                w.writerow([dname, mname, f"{r.eer:.4f}", f"{r.auc:.4f}",
                            f"{r.tar_at_far(0.01):.4f}"])
    print("\nwrote results/verification.csv + figures")


if __name__ == "__main__":
    main()
