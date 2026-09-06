"""Integration tests on the real Olivetti dataset: data handling, no leakage,
end-to-end recognition."""

import numpy as np
import pytest

from classifiers import NearestNeighbor, build_classifier
from data import IMAGE_SHAPE, load_olivetti, stratified_split
from eigenfaces import Eigenfaces
from evaluation import accuracy, component_sweep, confusion_matrix


@pytest.fixture(scope="module")
def dataset():
    return load_olivetti()


@pytest.fixture(scope="module")
def split(dataset):
    return stratified_split(dataset, n_train=7, n_val=1, n_test=2, seed=0)


def test_dataset_dimensions(dataset):
    assert dataset.X.shape == (400, 4096)
    assert dataset.y.shape == (400,)
    assert dataset.images.shape == (400, *IMAGE_SHAPE)
    assert dataset.X.min() >= 0.0 and dataset.X.max() <= 1.0


def test_labels_aligned_with_images(dataset):
    # Olivetti is 10 contiguous images per person, ids 0..39.
    assert set(dataset.y.tolist()) == set(range(40))
    assert np.bincount(dataset.y).tolist() == [10] * 40


def test_split_sizes(split):
    assert len(split.train) == 40 * 7
    assert len(split.val) == 40 * 1
    assert len(split.test) == 40 * 2


def test_split_is_stratified(split):
    for part in (split.train, split.val, split.test):
        assert set(part.y.tolist()) == set(range(40))


def test_no_train_test_leakage(dataset):
    """Every original image lands in exactly one partition."""
    split = stratified_split(dataset, n_train=7, n_val=1, n_test=2, seed=0)

    def keys(part):
        # (person, rounded pixel signature) uniquely identifies an image.
        return {
            (int(y), hash(np.round(x, 6).tobytes()))
            for x, y in zip(part.X, part.y)
        }

    ktr, kva, kte = keys(split.train), keys(split.val), keys(split.test)
    assert not (ktr & kva)
    assert not (ktr & kte)
    assert not (kva & kte)
    assert len(ktr | kva | kte) == 400


def test_split_is_deterministic(dataset):
    a = stratified_split(dataset, seed=0)
    b = stratified_split(dataset, seed=0)
    np.testing.assert_array_equal(a.train.X, b.train.X)
    np.testing.assert_array_equal(a.test.y, b.test.y)


def test_split_seed_changes_partition(dataset):
    a = stratified_split(dataset, seed=0)
    b = stratified_split(dataset, seed=1)
    assert not np.array_equal(a.train.X, b.train.X)


def test_bad_split_sizes_raise(dataset):
    with pytest.raises(ValueError):
        stratified_split(dataset, n_train=5, n_val=2, n_test=2, seed=0)


def test_eigenface_shapes(split):
    m = Eigenfaces(n_components=16).fit(split.train.X)
    assert m.components_.shape == (16, 4096)
    assert m.eigenface_images(16).shape == (16, 64, 64)
    assert m.mean_face_image().shape == (64, 64)


def test_recognition_beats_chance(split):
    m = Eigenfaces(n_components=50).fit(split.train.X)
    Ztr = m.transform(split.train.X, k=50)
    Zte = m.transform(split.test.X, k=50)
    nn = NearestNeighbor().fit(Ztr, split.train.y)
    acc = accuracy(split.test.y, nn.predict(Zte))
    assert acc > 0.85  # chance is 1/40 = 0.025


def test_eigenfaces_beat_raw_pixels_at_low_dim(split):
    """20-d eigenface 1-NN should be at least as good as raw-pixel 1-NN."""
    raw = NearestNeighbor().fit(split.train.X, split.train.y)
    raw_acc = accuracy(split.test.y, raw.predict(split.test.X))

    m = Eigenfaces(n_components=20).fit(split.train.X)
    eig = NearestNeighbor().fit(
        m.transform(split.train.X, k=20), split.train.y
    )
    eig_acc = accuracy(split.test.y, eig.predict(m.transform(split.test.X, k=20)))
    assert eig_acc >= raw_acc - 1e-9


def test_accuracy_improves_from_few_to_many_components(split):
    rows = component_sweep(split.train, split.test, [2, 40], classifier="1nn", seed=0)
    assert rows[1].accuracy > rows[0].accuracy


def test_nearest_neighbor_margin_diagnostics(split):
    m = Eigenfaces(n_components=40).fit(split.train.X)
    nn = NearestNeighbor().fit(m.transform(split.train.X, k=40), split.train.y)
    info = nn.analyze(m.transform(split.test.X, k=40))
    assert info.pred.shape == (len(split.test),)
    assert np.all(info.d2 >= info.d1 - 1e-9)
    np.testing.assert_allclose(info.margin, info.d2 - info.d1)


def test_confusion_matrix_row_sums(split):
    m = Eigenfaces(n_components=40).fit(split.train.X)
    clf = build_classifier("linear_svm", seed=0)
    clf.fit(m.transform(split.train.X, k=40), split.train.y)
    pred = clf.predict(m.transform(split.test.X, k=40))
    cm = confusion_matrix(split.test.y, pred, 40)
    assert cm.sum() == len(split.test)
    np.testing.assert_array_equal(cm.sum(axis=1), np.full(40, 2))


def test_reconstruction_mse_k40_beats_k20(split):
    m = Eigenfaces(n_components=None).fit(split.train.X)
    assert m.reconstruction_mse(split.test.X, k=40) < m.reconstruction_mse(
        split.test.X, k=20
    )
