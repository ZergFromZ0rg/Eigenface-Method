"""Metrics and experiment helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from classifiers import build_classifier
from data import FaceDataset
from eigenfaces import Eigenfaces


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows = true label, columns = predicted label."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(np.asarray(y_true), np.asarray(y_pred)):
        cm[int(t), int(p)] += 1
    return cm


@dataclass
class SweepRow:
    k: int
    accuracy: float
    explained_variance: float          # cumulative EV(k)
    reconstruction_mse: float          # on the evaluation set
    fit_seconds: float
    predict_seconds: float


def component_sweep(
    train: FaceDataset,
    evalset: FaceDataset,
    ks: list[int],
    *,
    classifier: str = "1nn",
    seed: int = 0,
    mse_on: FaceDataset | None = None,
) -> list[SweepRow]:
    """Fit one Eigenfaces model, then sweep ``k`` for a given classifier.

    A single Eigenfaces model is fitted with the largest ``k``; every smaller
    ``k`` just slices ``components_``, which is exactly how PCA truncation
    works and keeps the sweep cheap.
    """
    ks = sorted(k for k in ks if k >= 1)
    model = Eigenfaces(n_components=max(ks))
    t0 = time.perf_counter()
    model.fit(train.X)
    base_fit = time.perf_counter() - t0

    mse_set = mse_on if mse_on is not None else evalset
    cum_ev = model.cumulative_explained_variance()

    rows: list[SweepRow] = []
    for k in ks:
        k_eff = min(k, model.max_components)
        Ztr = model.transform(train.X, k=k_eff)
        Zev = model.transform(evalset.X, k=k_eff)

        clf = build_classifier(classifier, seed=seed)
        t0 = time.perf_counter()
        clf.fit(Ztr, train.y)
        fit_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred = clf.predict(Zev)
        pred_s = time.perf_counter() - t0

        rows.append(
            SweepRow(
                k=k_eff,
                accuracy=accuracy(evalset.y, pred),
                explained_variance=float(cum_ev[k_eff - 1]),
                reconstruction_mse=model.reconstruction_mse(mse_set.X, k=k_eff),
                fit_seconds=base_fit + fit_s,
                predict_seconds=pred_s,
            )
        )
    return rows


@dataclass
class BenchRow:
    representation: str
    classifier: str
    n_features: int
    accuracy: float
    train_seconds: float
    inference_seconds: float
    extra: dict = field(default_factory=dict)


def benchmark_classifier(
    train: FaceDataset,
    evalset: FaceDataset,
    *,
    representation: str,
    classifier: str,
    eigen_model: Eigenfaces | None = None,
    k: int | None = None,
    seed: int = 0,
) -> BenchRow:
    """Time + score one (representation, classifier) pair.

    ``representation`` is ``"raw"`` or ``"eigen"``. For ``"eigen"`` an already
    fitted :class:`Eigenfaces` model and a ``k`` must be supplied; its
    transform time is folded into ``train_seconds`` / ``inference_seconds``.
    """
    if representation == "raw":
        Xtr, Xev = train.X, evalset.X
        transform_train = transform_infer = 0.0
    elif representation == "eigen":
        if eigen_model is None or k is None:
            raise ValueError("representation='eigen' needs eigen_model and k")
        t0 = time.perf_counter()
        Xtr = eigen_model.transform(train.X, k=k)
        transform_train = time.perf_counter() - t0
        t0 = time.perf_counter()
        Xev = eigen_model.transform(evalset.X, k=k)
        transform_infer = time.perf_counter() - t0
    else:
        raise ValueError(representation)

    clf = build_classifier(classifier, seed=seed)
    t0 = time.perf_counter()
    clf.fit(Xtr, train.y)
    train_s = time.perf_counter() - t0 + transform_train

    t0 = time.perf_counter()
    pred = clf.predict(Xev)
    infer_s = time.perf_counter() - t0 + transform_infer

    return BenchRow(
        representation=representation,
        classifier=classifier,
        n_features=int(Xtr.shape[1]),
        accuracy=accuracy(evalset.y, pred),
        train_seconds=train_s,
        inference_seconds=infer_s,
    )


def most_confused_pairs(cm: np.ndarray, top: int = 5) -> list[tuple[int, int, int]]:
    """Return ``(true, pred, count)`` for the largest off-diagonal entries."""
    pairs = []
    n = cm.shape[0]
    for t in range(n):
        for p in range(n):
            if t != p and cm[t, p] > 0:
                pairs.append((t, p, int(cm[t, p])))
    pairs.sort(key=lambda r: r[2], reverse=True)
    return pairs[:top]
