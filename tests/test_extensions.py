"""Tests for the depth extensions: whitening, whitened-cosine 1-NN, dropped
leading components, Fisherfaces, repeated-CV folds, and open-set recognition."""

import numpy as np
import pytest

from classifiers import NearestNeighbor
from data import (
    load_olivetti,
    open_set_split,
    repeated_stratified_folds,
    stratified_split,
)
from eigenfaces import Eigenfaces
from evaluation import accuracy, auc, dir_at_far, open_set_curve, repeated_cv
from fisherfaces import Fisherfaces


@pytest.fixture(scope="module")
def dataset():
    return load_olivetti()


@pytest.fixture(scope="module")
def split(dataset):
    return stratified_split(dataset, n_train=7, n_val=1, n_test=2, seed=0)


# ------------------------------------------------------------ whitening
def test_whitened_transform_has_unit_variance(split):
    m = Eigenfaces(n_components=50).fit(split.train.X)
    Z = m.transform(split.train.X, k=50, whiten=True)
    # Per-component variance ~ 1 (population; explained_variance_ uses 1/N).
    assert np.allclose(Z.var(axis=0), 1.0, atol=0.05)


def test_whiten_roundtrip(split):
    m = Eigenfaces(n_components=40).fit(split.train.X)
    Z = m.transform(split.test.X, k=40, whiten=True)
    Xhat = m.inverse_transform(Z, whiten=True)
    Xhat2 = m.reconstruct(split.test.X, k=40)
    np.testing.assert_allclose(Xhat, Xhat2, atol=1e-8)


def test_drop_first_changes_representation(split):
    m = Eigenfaces(n_components=50).fit(split.train.X)
    z_full = m.transform(split.test.X, k=50)
    z_drop = m.transform(split.test.X, k=50, drop_first=3)
    assert z_drop.shape[1] == 47
    np.testing.assert_allclose(z_drop, z_full[:, 3:])


def test_drop_first_must_be_less_than_k(split):
    m = Eigenfaces(n_components=10).fit(split.train.X)
    with pytest.raises(ValueError):
        m.transform(split.test.X, k=5, drop_first=5)


# ------------------------------------------------------- cosine 1-NN
def test_cosine_metric_matches_manual(split):
    m = Eigenfaces(n_components=30).fit(split.train.X)
    Ztr = m.transform(split.train.X, k=30, whiten=True)
    Zte = m.transform(split.test.X, k=30, whiten=True)
    nn = NearestNeighbor(metric="cosine").fit(Ztr, split.train.y)

    a = Zte[0] / np.linalg.norm(Zte[0])
    b = Ztr / np.linalg.norm(Ztr, axis=1, keepdims=True)
    manual = split.train.y[np.argmax(b @ a)]
    assert nn.predict(Zte[:1])[0] == manual


def test_whitened_cosine_not_worse_than_euclidean(split):
    m = Eigenfaces(n_components=100).fit(split.train.X)
    eu = NearestNeighbor("euclidean").fit(m.transform(split.train.X, k=100), split.train.y)
    eu_acc = accuracy(split.test.y, eu.predict(m.transform(split.test.X, k=100)))
    wc = NearestNeighbor("cosine").fit(
        m.transform(split.train.X, k=100, whiten=True), split.train.y
    )
    wc_acc = accuracy(
        split.test.y, wc.predict(m.transform(split.test.X, k=100, whiten=True))
    )
    assert wc_acc >= eu_acc - 1e-9


# ---------------------------------------------------------- Fisherfaces
def test_fisherfaces_at_most_c_minus_one_dims(split):
    f = Fisherfaces().fit(split.train.X, split.train.y)
    assert f.components_.shape == (39, 4096)
    assert f.transform(split.test.X).shape == (len(split.test), 39)


def test_fisherfaces_respects_n_components(split):
    f = Fisherfaces(n_components=10).fit(split.train.X, split.train.y)
    assert f.components_.shape[0] == 10


def test_fisherfaces_recognition(split):
    f = Fisherfaces().fit(split.train.X, split.train.y)
    nn = NearestNeighbor().fit(f.transform(split.train.X), split.train.y)
    assert accuracy(split.test.y, nn.predict(f.transform(split.test.X))) > 0.9


def test_fisherfaces_lda_matches_sklearn_subspace(split):
    """Our NumPy LDA and sklearn's must span the same subspace of PCA space."""
    lda_mod = pytest.importorskip("sklearn.discriminant_analysis")
    from scipy.linalg import subspace_angles

    f = Fisherfaces().fit(split.train.X, split.train.y)
    n_pca = f.scalings_.shape[0]
    Z = f.pca.transform(split.train.X, k=n_pca)
    ref = lda_mod.LinearDiscriminantAnalysis(solver="eigen").fit(Z, split.train.y)
    ang = subspace_angles(f.scalings_, ref.scalings_[:, : f.scalings_.shape[1]])
    assert np.max(ang) < 1e-6


# --------------------------------------------------- repeated CV folds
def test_repeated_folds_sizes_and_count(dataset):
    folds = list(repeated_stratified_folds(dataset, n_splits=5, n_repeats=3, seed=0))
    assert len(folds) == 15
    for train, test in folds:
        assert len(test) == 40 * 2  # 10 imgs / 5 splits
        assert len(train) == 40 * 8
        assert set(test.y.tolist()) == set(range(40))


def test_repeated_folds_no_leakage(dataset):
    for train, test in repeated_stratified_folds(dataset, n_splits=5, n_repeats=2, seed=1):
        tr = {hash(np.round(x, 6).tobytes()) for x in train.X}
        te = {hash(np.round(x, 6).tobytes()) for x in test.X}
        assert not (tr & te)
        assert len(tr) + len(te) == 400


def test_repeated_folds_deterministic(dataset):
    a = list(repeated_stratified_folds(dataset, n_splits=5, n_repeats=2, seed=0))
    b = list(repeated_stratified_folds(dataset, n_splits=5, n_repeats=2, seed=0))
    for (ta, _), (tb, _) in zip(a, b):
        np.testing.assert_array_equal(ta.X, tb.X)


def test_repeated_cv_summary(dataset):
    def ev(train, test):
        m = Eigenfaces(n_components=20).fit(train.X)
        nn = NearestNeighbor().fit(m.transform(train.X, k=20), train.y)
        return accuracy(test.y, nn.predict(m.transform(test.X, k=20)))

    res = repeated_cv(dataset, ev, n_splits=5, n_repeats=2, seed=0)
    assert res.scores.size == 10
    assert 0.8 < res.mean < 1.0
    lo, hi = res.ci95()
    assert lo < res.mean < hi


# --------------------------------------------------- open-set recognition
def test_open_set_split_partitions_identities(dataset):
    osp = open_set_split(dataset, n_gallery_ids=30, n_gallery_train=7, seed=0)
    assert set(osp.gallery_ids.tolist()) | set(osp.unknown_ids.tolist()) == set(range(40))
    assert not (set(osp.gallery_ids.tolist()) & set(osp.unknown_ids.tolist()))
    # Unknown probe identities never appear in the gallery.
    assert not (set(osp.unknown_probes.y.tolist()) & set(osp.gallery.y.tolist()))
    assert set(osp.known_probes.y.tolist()) == set(osp.gallery_ids.tolist())
    assert len(osp.gallery) == 30 * 7
    assert len(osp.known_probes) == 30 * 3
    assert len(osp.unknown_probes) == 10 * 10


def test_open_set_no_image_leakage(dataset):
    osp = open_set_split(dataset, n_gallery_ids=30, n_gallery_train=7, seed=2)
    g = {hash(np.round(x, 6).tobytes()) for x in osp.gallery.X}
    kp = {hash(np.round(x, 6).tobytes()) for x in osp.known_probes.X}
    assert not (g & kp)


def test_open_set_curve_bounds_and_auc(dataset):
    osp = open_set_split(dataset, n_gallery_ids=30, n_gallery_train=7, seed=0)
    m = Eigenfaces(n_components=100).fit(osp.gallery.X)
    nn = NearestNeighbor(metric="cosine").fit(
        m.transform(osp.gallery.X, k=100, whiten=True), osp.gallery.y
    )
    known = m.transform(osp.known_probes.X, k=100, whiten=True)
    unknown = m.transform(osp.unknown_probes.X, k=100, whiten=True)
    correct = nn.predict(known) == osp.known_probes.y
    far, dr, _ = open_set_curve(
        nn.nearest_distance(known), correct, nn.nearest_distance(unknown)
    )
    assert far.min() >= 0 and far.max() <= 1
    assert dr.min() >= 0 and dr.max() <= 1
    assert np.all(np.diff(np.sort(far)) >= -1e-12)
    a = auc(far, dr)
    assert a > 0.7  # comfortably better than chance (0.5)
    assert 0 <= dir_at_far(far, dr, 0.1) <= 1
