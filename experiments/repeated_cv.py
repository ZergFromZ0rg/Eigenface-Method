"""Repeated stratified k-fold cross-validation with error bars.

The single 7/1/2 split gives point estimates with no uncertainty. Here every
method is evaluated over ``CV_SPLITS * CV_REPEATS`` folds so the reported
accuracy carries a 95% confidence interval.

Produces:
  results/figures/repeated_cv.png
  results/repeated_cv.csv
"""

import csv

import _bootstrap  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from classifiers import NearestNeighbor, build_classifier
from config import CV_REPEATS, CV_SPLITS, SEED
from data import load_olivetti
from eigenfaces import Eigenfaces
from evaluation import accuracy, repeated_cv
from fisherfaces import Fisherfaces
from plots import _save

OUT = _bootstrap.RESULTS_DIR
FIG = _bootstrap.FIGURES_DIR


def eigen_eval(k, *, whiten=False, metric="euclidean", clf=None):
    def _fn(train, test):
        m = Eigenfaces(n_components=k).fit(train.X)
        Ztr = m.transform(train.X, k=k, whiten=whiten)
        Zte = m.transform(test.X, k=k, whiten=whiten)
        model = NearestNeighbor(metric=metric) if clf is None else build_classifier(clf, seed=SEED)
        model.fit(Ztr, train.y)
        return accuracy(test.y, model.predict(Zte))
    return _fn


def raw_eval(clf):
    def _fn(train, test):
        model = NearestNeighbor() if clf == "1nn" else build_classifier(clf, seed=SEED)
        model.fit(train.X, train.y)
        return accuracy(test.y, model.predict(test.X))
    return _fn


def fisher_eval(train, test):
    f = Fisherfaces().fit(train.X, train.y)
    nn = NearestNeighbor().fit(f.transform(train.X), train.y)
    return accuracy(test.y, nn.predict(f.transform(test.X)))


def main() -> None:
    ds = load_olivetti()
    methods = {
        "raw pixels + 1-NN": raw_eval("1nn"),
        "raw pixels + linear SVM": raw_eval("linear_svm"),
        "eigenfaces(20) + 1-NN": eigen_eval(20),
        "eigenfaces(20) + whitened cosine": eigen_eval(20, whiten=True, metric="cosine"),
        "eigenfaces(150) + linear SVM": eigen_eval(150, clf="linear_svm"),
        "eigenfaces(150) + RBF SVM": eigen_eval(150, clf="rbf_svm"),
        "fisherfaces(39) + 1-NN": fisher_eval,
    }

    results = []
    for name, fn in methods.items():
        res = repeated_cv(ds, fn, name=name, n_splits=CV_SPLITS,
                          n_repeats=CV_REPEATS, seed=SEED)
        lo, hi = res.ci95()
        results.append(res)
        print(f"{name:38s} {res.mean:.3f} ± {1.96 * res.sem:.3f}  "
              f"[{lo:.3f}, {hi:.3f}]  (n={res.scores.size})")

    with open(OUT / "repeated_cv.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "mean_accuracy", "std", "sem", "ci95_low", "ci95_high", "n_folds"])
        for r in results:
            lo, hi = r.ci95()
            w.writerow([r.name, f"{r.mean:.4f}", f"{r.std:.4f}", f"{r.sem:.4f}",
                        f"{lo:.4f}", f"{hi:.4f}", r.scores.size])

    order = np.argsort([r.mean for r in results])
    names = [results[i].name for i in order]
    means = [results[i].mean for i in order]
    errs = [1.96 * results[i].sem for i in order]

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    y = np.arange(len(names))
    ax.barh(y, means, xerr=errs, capsize=4)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Cross-validated accuracy (95% CI)")
    ax.set_xlim(min(means) - 0.06, 1.03)
    ax.set_title(f"Repeated stratified {CV_SPLITS}-fold CV x {CV_REPEATS} "
                 f"({results[0].scores.size} folds/method)")
    for yi, m, e in zip(y, means, errs):
        ax.annotate(f"{m:.3f}±{e:.3f}", (m + e, yi), textcoords="offset points",
                    xytext=(6, 0), va="center", fontsize=8)
    ax.grid(alpha=0.3, axis="x")
    _save(fig, FIG / "repeated_cv.png")
    print("wrote results/repeated_cv.csv + figure")


if __name__ == "__main__":
    main()
