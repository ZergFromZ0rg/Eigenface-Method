"""Open-set recognition: reject identities that were never enrolled.

Closed-set recognition forces every probe onto one of the gallery identities.
In the open set, some probes belong to people the system has never seen and
should be rejected. We score each probe with a novelty measure (lower = more
likely a known person), accept when score <= threshold, and trace the
detection-and-identification rate (DIR) against the false-alarm rate (FAR).

Scores compared:
  - NN distance in whitened eigenspace (cosine)
  - NN distance in eigenspace (Euclidean)
  - DFFS: reconstruction-residual norm (distance *from* face space)

Produces:
  results/figures/open_set_roc.png
  results/figures/open_set_scores.png
  results/open_set.csv
"""

import csv

import _bootstrap  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from classifiers import NearestNeighbor
from config import N_GALLERY_IDS, N_GALLERY_TRAIN, OPEN_SET_K, SEED
from data import load_olivetti, open_set_split
from eigenfaces import Eigenfaces
from evaluation import auc, dir_at_far, open_set_curve
from plots import _save

FIG = _bootstrap.FIGURES_DIR
OUT = _bootstrap.RESULTS_DIR


def main() -> None:
    ds = load_olivetti()
    osp = open_set_split(ds, n_gallery_ids=N_GALLERY_IDS,
                         n_gallery_train=N_GALLERY_TRAIN, seed=SEED)
    print(f"enrolled {len(osp.gallery_ids)} ids ({len(osp.gallery)} gallery imgs), "
          f"{len(osp.known_probes)} known probes, "
          f"{len(osp.unknown_probes)} unknown probes")

    model = Eigenfaces(n_components=OPEN_SET_K).fit(osp.gallery.X)
    K = min(OPEN_SET_K, model.max_components)

    def project(X, whiten):
        return model.transform(X, k=K, whiten=whiten)

    scorers = {}

    # 1-NN distance scores (whitened cosine + plain Euclidean).
    for tag, whiten, metric in [("whitened cosine NN", True, "cosine"),
                                ("Euclidean NN", False, "euclidean")]:
        nn = NearestNeighbor(metric=metric).fit(project(osp.gallery.X, whiten), osp.gallery.y)
        known_pred = nn.predict(project(osp.known_probes.X, whiten))
        scorers[tag] = dict(
            known=nn.nearest_distance(project(osp.known_probes.X, whiten)),
            unknown=nn.nearest_distance(project(osp.unknown_probes.X, whiten)),
            correct=known_pred == osp.known_probes.y,
        )

    # DFFS: residual norm after projecting onto K eigenfaces (identity from
    # whitened-cosine NN, so "identification correct" is comparable).
    nn_id = NearestNeighbor(metric="cosine").fit(project(osp.gallery.X, True), osp.gallery.y)
    dffs_correct = nn_id.predict(project(osp.known_probes.X, True)) == osp.known_probes.y
    scorers["DFFS (residual norm)"] = dict(
        known=model.distance_from_face_space(osp.known_probes.X, k=K),
        unknown=model.distance_from_face_space(osp.unknown_probes.X, k=K),
        correct=dffs_correct,
    )

    # ---- ROC-style plot ----
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    rows = []
    for tag, d in scorers.items():
        far, dr, _ = open_set_curve(d["known"], d["correct"], d["unknown"])
        a = auc(far, dr)
        d10 = dir_at_far(far, dr, 0.10)
        ax.plot(far, dr, label=f"{tag} (AUC={a:.2f}, DIR@0.1={d10:.2f})")
        rows.append((tag, a, d10, dir_at_far(far, dr, 0.01)))
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("False-alarm rate (unknown accepted)")
    ax.set_ylabel("Detection & identification rate")
    ax.set_title(f"Open-set recognition ({len(osp.gallery_ids)} enrolled / "
                 f"{len(osp.unknown_ids)} unknown ids)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, FIG / "open_set_roc.png")

    # ---- score histograms for the best scorer ----
    best_tag = max(rows, key=lambda r: r[1])[0]
    d = scorers[best_tag]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    lo = min(d["known"].min(), d["unknown"].min())
    hi = max(np.percentile(np.concatenate([d["known"], d["unknown"]]), 99), lo + 1e-6)
    bins = np.linspace(lo, hi, 30)
    ax.hist(d["known"], bins=bins, alpha=0.6, density=True, label="known probes")
    ax.hist(d["unknown"], bins=bins, alpha=0.6, density=True, label="unknown probes")
    ax.set_xlabel(f"novelty score -- {best_tag}")
    ax.set_ylabel("density")
    ax.set_title("Known vs. unknown probe scores")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, FIG / "open_set_scores.png")

    with open(OUT / "open_set.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["score", "roc_auc", "DIR_at_FAR_0.10", "DIR_at_FAR_0.01"])
        for tag, a, d10, d01 in rows:
            w.writerow([tag, f"{a:.4f}", f"{d10:.4f}", f"{d01:.4f}"])

    for tag, a, d10, d01 in rows:
        print(f"{tag:24s} AUC={a:.3f}  DIR@FAR=0.10 {d10:.3f}  DIR@FAR=0.01 {d01:.3f}")
    print("wrote results/open_set.csv + figures")


if __name__ == "__main__":
    main()
