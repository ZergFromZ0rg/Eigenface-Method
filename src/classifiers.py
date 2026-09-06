"""Classifiers for face recognition.

- :class:`NearestNeighbor` -- a hand-written 1-NN (Euclidean) that also
  exposes the nearest / second-nearest distances for confidence analysis.
- :func:`build_classifier` -- factory for the sklearn models compared in the
  experiments (logistic regression, linear SVM, RBF SVM), plus ``"1nn"``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NeighborInfo:
    """Per-sample nearest-neighbor diagnostics."""

    pred: np.ndarray        # (n,) predicted label
    d1: np.ndarray          # (n,) distance to nearest training sample
    d2: np.ndarray          # (n,) distance to nearest sample of a *different* label
    margin: np.ndarray      # (n,) d2 - d1  (small => ambiguous)
    nn_index: np.ndarray    # (n,) index of nearest training sample


class NearestNeighbor:
    """1-nearest-neighbor classifier (NumPy only).

    ``metric="euclidean"`` (default) or ``metric="cosine"`` (distance
    ``1 - cos(a, b)``). Cosine on whitened eigenface coordinates is the
    classic strong Eigenfaces baseline.
    """

    def __init__(self, metric: str = "euclidean") -> None:
        if metric not in {"euclidean", "cosine"}:
            raise ValueError(f"unknown metric {metric!r}")
        self.metric = metric
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NearestNeighbor":
        self._X = np.asarray(X, dtype=np.float64)
        self._y = np.asarray(y)
        return self

    def _distances(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.metric == "cosine":
            a = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
            b = self._X / (np.linalg.norm(self._X, axis=1, keepdims=True) + 1e-12)
            return 1.0 - a @ b.T
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b  (clipped for round-off)
        d2 = (
            np.sum(X**2, axis=1)[:, None]
            + np.sum(self._X**2, axis=1)[None, :]
            - 2.0 * X @ self._X.T
        )
        return np.sqrt(np.maximum(d2, 0.0))

    def nearest_distance(self, X: np.ndarray) -> np.ndarray:
        """Distance to the single closest training sample (open-set score)."""
        self._check_fitted()
        return np.min(self._distances(X), axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        dist = self._distances(X)
        return self._y[np.argmin(dist, axis=1)]

    def analyze(self, X: np.ndarray) -> NeighborInfo:
        """Return predictions plus nearest / second-nearest diagnostics."""
        self._check_fitted()
        dist = self._distances(X)
        nn_index = np.argmin(dist, axis=1)
        pred = self._y[nn_index]
        d1 = dist[np.arange(dist.shape[0]), nn_index]

        # d2 = distance to the closest training sample whose label differs
        # from the predicted label (the runner-up identity).
        same_label = self._y[None, :] == pred[:, None]
        masked = np.where(same_label, np.inf, dist)
        d2 = np.min(masked, axis=1)

        return NeighborInfo(
            pred=pred, d1=d1, d2=d2, margin=d2 - d1, nn_index=nn_index
        )

    def _check_fitted(self) -> None:
        if self._X is None:
            raise RuntimeError("NearestNeighbor is not fitted")


def build_classifier(name: str, *, seed: int = 0):
    """Return an unfitted estimator with a ``fit`` / ``predict`` API.

    Names: ``"1nn"``, ``"logreg"``, ``"linear_svm"``, ``"rbf_svm"``.
    Hyper-parameters here are sensible defaults; the experiments tune the
    key ones on the validation split.
    """
    name = name.lower()
    if name in {"1nn", "knn", "nearest_neighbor"}:
        return NearestNeighbor()
    if name in {"1nn_cosine", "cosine", "whitened_cosine"}:
        return NearestNeighbor(metric="cosine")

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if name in {"logreg", "logistic", "logistic_regression"}:
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, C=1.0, random_state=seed),
        )
    if name in {"linear_svm", "svm_linear", "linsvm"}:
        return make_pipeline(
            StandardScaler(),
            SVC(kernel="linear", C=1.0, random_state=seed),
        )
    if name in {"rbf_svm", "svm_rbf", "svm"}:
        return make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=10.0, gamma="scale", random_state=seed),
        )
    raise ValueError(f"unknown classifier {name!r}")


CLASSIFIER_NAMES = ("1nn", "logreg", "linear_svm", "rbf_svm")
