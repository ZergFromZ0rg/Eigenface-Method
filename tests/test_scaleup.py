"""Tests for LFW support, non-square images, verification EER, and the
perturbation helpers used by the alignment ablation."""

import numpy as np
import pytest

import perturb
from classifiers import NearestNeighbor
from data import (
    FaceDataset,
    load_olivetti,
    stratified_fraction_split,
    subject_disjoint_split,
)
from eigenfaces import Eigenfaces
from evaluation import accuracy
from verification import (
    cosine_scores,
    make_verification_pairs,
    negative_euclidean_scores,
    verification_metrics,
)


@pytest.fixture(scope="module")
def olivetti():
    return load_olivetti()


# ------------------------------------------------------- non-square images
def test_eigenfaces_non_square_shape():
    rng = np.random.default_rng(0)
    X = rng.random((60, 62 * 47))
    m = Eigenfaces(n_components=10).fit(X, image_shape=(62, 47))
    assert m.mean_face_image().shape == (62, 47)
    assert m.eigenface_images(5).shape == (5, 62, 47)


def test_eigenfaces_infers_square_shape():
    rng = np.random.default_rng(0)
    m = Eigenfaces(n_components=5).fit(rng.random((30, 4096)))
    assert m.image_shape == (64, 64)


def test_eigenfaces_unknown_shape_raises():
    rng = np.random.default_rng(0)
    m = Eigenfaces(n_components=3).fit(rng.random((20, 30)))  # 30 not square
    assert m.image_shape is None
    with pytest.raises(ValueError):
        m.mean_face_image()


def test_facedataset_carries_image_shape():
    ds = FaceDataset(np.zeros((4, 6)), np.array([0, 0, 1, 1]), image_shape=(2, 3))
    assert ds.images.shape == (4, 2, 3)
    assert ds.n_classes == 2


# ------------------------------------------------------------ data splits
def test_subject_disjoint_split_shares_no_identities(olivetti):
    fit, ev = subject_disjoint_split(olivetti, frac_fit=0.5, seed=0)
    assert not (set(fit.y.tolist()) & set(ev.y.tolist()))
    assert fit.n_classes + ev.n_classes == 40
    assert len(fit) + len(ev) == 400


def test_stratified_fraction_split_covers_all_classes(olivetti):
    tr, te = stratified_fraction_split(olivetti, train_frac=0.6, seed=0)
    assert set(tr.y.tolist()) == set(range(40))
    assert set(te.y.tolist()) == set(range(40))
    assert len(tr) + len(te) == 400


# --------------------------------------------------------- verification
def test_pairs_are_balanced_and_valid():
    y = np.repeat(np.arange(10), 5)
    a, b, g = make_verification_pairs(y, n_pairs=200, seed=0)
    assert g.sum() == (~g).sum()
    assert np.all(y[a[g]] == y[b[g]])       # genuine pairs: same label
    assert np.all(y[a[~g]] != y[b[~g]])     # impostor pairs: different label
    assert np.all(a != b)


def test_verification_metrics_perfect_separation():
    is_gen = np.array([True] * 50 + [False] * 50)
    scores = np.where(is_gen, 1.0, 0.0) + np.random.default_rng(0).normal(0, 1e-6, 100)
    r = verification_metrics(scores, is_gen)
    assert r.eer < 1e-6
    assert r.auc > 0.999
    assert r.tar_at_far(0.01) == pytest.approx(1.0, abs=1e-6)


def test_verification_metrics_chance():
    rng = np.random.default_rng(0)
    is_gen = rng.random(2000) < 0.5
    scores = rng.random(2000)  # independent of label
    r = verification_metrics(scores, is_gen)
    assert 0.4 < r.eer < 0.6
    assert 0.45 < r.auc < 0.55


def test_eigenfaces_verification_beats_raw(olivetti):
    fit, ev = subject_disjoint_split(olivetti, frac_fit=0.5, seed=0)
    a, b, g = make_verification_pairs(ev.y, n_pairs=3000, seed=1)
    raw = verification_metrics(negative_euclidean_scores(ev.X, a, b), g)

    eig = Eigenfaces(n_components=120).fit(fit.X)
    Zw = eig.transform(ev.X, k=100, whiten=True)
    wc = verification_metrics(cosine_scores(Zw, a, b), g)
    assert wc.eer < raw.eer
    assert wc.eer < 0.2  # decent on aligned Olivetti faces


# --------------------------------------------------------- perturbations
@pytest.fixture(scope="module")
def face(olivetti):
    return olivetti.X[0], olivetti.image_shape


@pytest.mark.parametrize("name", list(perturb.PERTURBATIONS))
def test_zero_magnitude_is_identity(face, name):
    x, shape = face
    spec = perturb.PERTURBATIONS[name]
    zero = {"translation": 0, "rotation": 0, "scale": 1.0, "occlusion": 0}[name]
    out = spec["fn"](x, shape, **{spec["kw"]: zero})
    np.testing.assert_allclose(out, x, atol=1e-9)


def test_perturbations_preserve_shape_and_range(face):
    x, shape = face
    batch = np.stack([x, x, x])
    for name, spec in perturb.PERTURBATIONS.items():
        out = spec["fn"](batch, shape, **{spec["kw"]: spec["values"][-1]})
        assert out.shape == batch.shape
        assert out.min() >= -1e-6 and out.max() <= 1 + 1e-6


def test_translation_changes_image(face):
    x, shape = face
    assert not np.allclose(perturb.translate(x, shape, dx=5), x)


def test_misalignment_hurts_recognition(olivetti):
    from data import stratified_split

    s = stratified_split(olivetti, n_train=7, n_val=1, n_test=2, seed=0)
    m = Eigenfaces(n_components=100).fit(s.train.X)
    nn = NearestNeighbor().fit(m.transform(s.train.X, k=100), s.train.y)

    clean = accuracy(s.test.y, nn.predict(m.transform(s.test.X, k=100)))
    shifted = perturb.translate(s.test.X, olivetti.image_shape, dx=5, dy=5)
    degraded = accuracy(s.test.y, nn.predict(m.transform(shifted, k=100)))
    assert degraded < clean - 0.1


# ------------------------------------------------------------------- LFW
def test_lfw_loads_if_available():
    from data import load_lfw

    try:
        ds = load_lfw()
    except Exception:  # noqa: BLE001
        pytest.skip("LFW not fetched (run scripts/fetch_lfw.py)")
    assert ds.X.ndim == 2
    assert ds.image_shape == (62, 47)
    assert ds.n_classes >= 2
    assert 0.0 <= ds.X.min() and ds.X.max() <= 1.0 + 1e-6
