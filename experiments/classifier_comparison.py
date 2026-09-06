"""Compare classifiers and representations.

Benchmark table (raw pixels vs. eigenfaces x {1-NN, logreg, linear SVM, RBF
SVM}) plus a confusion matrix and prediction-margin analysis for the final
model.

k is chosen on the validation split (per classifier); the test split is
scored exactly once.

Produces:
  results/figures/classifier_comparison.png
  results/figures/confusion_matrix.png
  results/figures/prediction_margin.png
  results/results.csv                      -- the headline benchmark table
  results/confused_pairs.csv
"""

import csv

import _bootstrap  # noqa: F401
import numpy as np

from classifiers import NearestNeighbor, build_classifier
from config import K_GRID, N_TEST, N_TRAIN, N_VAL, SEED
from data import load_olivetti, stratified_split
from eigenfaces import Eigenfaces
from evaluation import (
    accuracy,
    benchmark_classifier,
    confusion_matrix,
    most_confused_pairs,
)
from plots import (
    plot_confusion_matrix,
    plot_error_examples,
    plot_grouped_bars,
    plot_margin_hist,
)

FIG = _bootstrap.FIGURES_DIR
OUT = _bootstrap.RESULTS_DIR
CLASSIFIERS = ["1nn", "logreg", "linear_svm", "rbf_svm"]
PRETTY = {"1nn": "1-NN", "logreg": "Logistic Reg.",
          "linear_svm": "Linear SVM", "rbf_svm": "RBF SVM"}


def pick_k(model, train, val, clf_name):
    """Return (best_k, best_val_acc, mean_val_acc_over_grid).

    ``mean_val_acc`` is a tie-breaker: when two classifiers reach the same
    peak validation accuracy, prefer the one that is more robust across k.
    """
    accs = {}
    for k in K_GRID:
        k = min(k, model.max_components)
        clf = build_classifier(clf_name, seed=SEED)
        clf.fit(model.transform(train.X, k=k), train.y)
        accs[k] = accuracy(val.y, clf.predict(model.transform(val.X, k=k)))
    best_k = max(accs, key=lambda kk: (accs[kk], -kk))  # ties -> smaller k
    return best_k, accs[best_k], float(np.mean(list(accs.values())))


def main() -> None:
    ds = load_olivetti()
    split = stratified_split(ds, n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST, seed=SEED)
    n_classes = int(ds.y.max()) + 1

    model = Eigenfaces(n_components=max(K_GRID)).fit(split.train.X)

    rows = []
    # Baseline: raw-pixel 1-NN and raw-pixel linear SVM.
    rows.append(benchmark_classifier(split.train, split.test,
                representation="raw", classifier="1nn", seed=SEED))
    rows.append(benchmark_classifier(split.train, split.test,
                representation="raw", classifier="linear_svm", seed=SEED))

    chosen_k = {}
    val_score = {}  # clf -> (best_val_acc, mean_val_acc) used for model selection
    for clf_name in CLASSIFIERS:
        k, val_acc, mean_val = pick_k(model, split.train, split.val, clf_name)
        chosen_k[clf_name] = k
        val_score[clf_name] = (val_acc, mean_val)
        row = benchmark_classifier(split.train, split.test, representation="eigen",
                                   classifier=clf_name, eigen_model=model, k=k, seed=SEED)
        row.extra = {"k": k, "val_accuracy": round(val_acc, 4),
                     "mean_val_accuracy": round(mean_val, 4)}
        rows.append(row)
        print(f"{PRETTY[clf_name]:>14}: k={k:3d}  val={val_acc:.3f}  "
              f"(mean over grid {mean_val:.3f})  test={row.accuracy:.3f}")

    with open(OUT / "results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["representation", "classifier", "n_features", "k",
                    "val_accuracy", "test_accuracy", "train_seconds", "inference_seconds"])
        for r in rows:
            w.writerow([r.representation, r.classifier, r.n_features,
                        r.extra.get("k", ""), r.extra.get("val_accuracy", ""),
                        f"{r.accuracy:.4f}", f"{r.train_seconds:.4f}",
                        f"{r.inference_seconds:.5f}"])

    eigen_rows = [r for r in rows if r.representation == "eigen"]
    plot_grouped_bars([PRETTY[r.classifier] for r in eigen_rows],
                      [r.accuracy for r in eigen_rows],
                      "Test accuracy",
                      "Eigenface representation -- classifier comparison",
                      FIG / "classifier_comparison.png")

    # ---- Final model chosen on validation only (peak val acc, then
    #      robustness across k as the tie-breaker) ----
    best_name = max(CLASSIFIERS, key=lambda c: val_score[c])
    k = chosen_k[best_name]
    print(f"\nfinal model: {PRETTY[best_name]} on {k} eigenfaces")
    Ztr = model.transform(split.train.X, k=k)
    Zte = model.transform(split.test.X, k=k)
    final = build_classifier(best_name, seed=SEED).fit(Ztr, split.train.y)
    pred = final.predict(Zte)
    print(f"final test accuracy: {accuracy(split.test.y, pred):.4f}")

    cm = confusion_matrix(split.test.y, pred, n_classes)
    plot_confusion_matrix(cm, FIG / "confusion_matrix.png",
                          title=f"{PRETTY[best_name]} on {k} eigenfaces "
                                f"(test acc {accuracy(split.test.y, pred):.3f})")
    plot_error_examples(
        split.test.images, split.test.y, pred, pred != split.test.y,
        split.train.images, split.train.y, FIG / "error_examples.png",
    )
    confused = most_confused_pairs(cm, top=10)
    with open(OUT / "confused_pairs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true_identity", "predicted_identity", "count"])
        w.writerows(confused)
    if confused:
        print("most confused (true -> pred, count):", confused[:5])

    # ---- Prediction margin analysis (1-NN in eigenspace) ----
    nn = NearestNeighbor().fit(Ztr, split.train.y)
    info = nn.analyze(Zte)
    correct = info.pred == split.test.y
    plot_margin_hist(info.margin[correct], info.margin[~correct],
                     FIG / "prediction_margin.png")
    if (~correct).any():
        print(f"mean margin  correct={info.margin[correct].mean():.3f}  "
              f"incorrect={info.margin[~correct].mean():.3f}")
    print("wrote results/results.csv + figures")


if __name__ == "__main__":
    main()
