"""Alignment ablation: how fast does recognition break under misalignment?

Eigenfaces assume every pixel index maps to the same facial location. The
gallery/training images stay clean; each *probe* image is perturbed
(translation, rotation, scale, occlusion) with increasing magnitude and
recognition accuracy is recorded for four pipelines.

Produces:
  results/figures/alignment_ablation.png
  results/figures/perturbation_examples.png
  results/alignment_ablation.csv
"""

import csv

import _bootstrap  # noqa: F401
import matplotlib.pyplot as plt

import perturb
from classifiers import NearestNeighbor
from config import ALIGN_K, N_TEST, N_TRAIN, N_VAL, SEED
from data import load_olivetti, stratified_split
from eigenfaces import Eigenfaces
from evaluation import accuracy
from fisherfaces import Fisherfaces
from plots import _save

FIG = _bootstrap.FIGURES_DIR
OUT = _bootstrap.RESULTS_DIR


def build_pipelines(train, k):
    eig = Eigenfaces(n_components=k).fit(train.X, image_shape=train.image_shape)
    fish = Fisherfaces().fit(train.X, train.y, image_shape=train.image_shape)

    def raw(Xte):
        nn = NearestNeighbor().fit(train.X, train.y)
        return nn.predict(Xte)

    def eig_eu(Xte):
        nn = NearestNeighbor().fit(eig.transform(train.X, k=k), train.y)
        return nn.predict(eig.transform(Xte, k=k))

    def eig_wc(Xte):
        nn = NearestNeighbor("cosine").fit(eig.transform(train.X, k=k, whiten=True), train.y)
        return nn.predict(eig.transform(Xte, k=k, whiten=True))

    def fisher(Xte):
        nn = NearestNeighbor().fit(fish.transform(train.X), train.y)
        return nn.predict(fish.transform(Xte))

    return {"raw + 1-NN": raw, "eigenfaces + 1-NN": eig_eu,
            "eigenfaces + whitened cosine": eig_wc, "fisherfaces + 1-NN": fisher}


def main() -> None:
    ds = load_olivetti()
    split = stratified_split(ds, n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST, seed=SEED)
    train, test = split.train, split.test
    shape = ds.image_shape
    k = min(ALIGN_K, len(train) - train.n_classes - 1)

    pipes = build_pipelines(train, k)
    perts = perturb.PERTURBATIONS

    fig, axes = plt.subplots(1, len(perts), figsize=(4.6 * len(perts), 4.2))
    csv_rows = []
    for ax, (pname, spec) in zip(axes, perts.items()):
        xs = spec["values"]
        for label, predict in pipes.items():
            accs = []
            for v in xs:
                Xp = spec["fn"](test.X, shape, **{spec["kw"]: v})
                accs.append(accuracy(test.y, predict(Xp)))
                csv_rows.append((pname, label, v, accs[-1]))
            ax.plot(xs, accs, "o-", label=label)
        ax.set_title(pname)
        ax.set_xlabel(f"magnitude ({spec['unit']})")
        ax.set_ylabel("probe accuracy")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Recognition vs. probe misalignment ({k} components, "
                 f"clean gallery)", fontsize=12)
    _save(fig, FIG / "alignment_ablation.png")

    # Example perturbed faces (one identity, mid-magnitude per type).
    x = test.X[0]
    fig, ax = plt.subplots(1, len(perts) + 1, figsize=(2.0 * (len(perts) + 1), 2.3))
    ax[0].imshow(x.reshape(*shape), cmap="gray")
    ax[0].set_title("clean", fontsize=9)
    for a, (pname, spec) in zip(ax[1:], perts.items()):
        v = spec["values"][3]
        a.imshow(spec["fn"](x, shape, **{spec["kw"]: v}).reshape(*shape), cmap="gray")
        a.set_title(f"{pname}\n{spec['kw']}={v}", fontsize=8)
    for a in ax:
        a.axis("off")
    _save(fig, FIG / "perturbation_examples.png")

    with open(OUT / "alignment_ablation.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["perturbation", "method", "magnitude", "accuracy"])
        for row in csv_rows:
            w.writerow([row[0], row[1], row[2], f"{row[3]:.4f}"])

    # Headline: translation sensitivity.
    for label in pipes:
        base = next(a for p, m, v, a in csv_rows if p == "translation" and m == label and v == 0)
        at4 = next(a for p, m, v, a in csv_rows if p == "translation" and m == label and v == 4)
        print(f"{label:30s} translation 0px {base:.3f} -> 4px {at4:.3f}")
    print("wrote results/alignment_ablation.csv + figures")


if __name__ == "__main__":
    main()
