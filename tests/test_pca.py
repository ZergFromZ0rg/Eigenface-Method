"""Tests for the NumPy PCA / Eigenfaces implementation."""

import numpy as np
import pytest

from eigenfaces import Eigenfaces


@pytest.fixture(scope="module")
def toy_data():
    rng = np.random.default_rng(0)
    # 60 samples, 30 features, genuine low-rank structure + noise.
    basis = rng.standard_normal((5, 30))
    coeffs = rng.standard_normal((60, 5))
    X = coeffs @ basis + 0.01 * rng.standard_normal((60, 30))
    return X


def test_mean_face_matches_numpy(toy_data):
    m = Eigenfaces().fit(toy_data)
    np.testing.assert_allclose(m.mean_, toy_data.mean(axis=0))


def test_components_are_orthonormal(toy_data):
    m = Eigenfaces(n_components=10).fit(toy_data)
    gram = m.components_ @ m.components_.T
    np.testing.assert_allclose(gram, np.eye(10), atol=1e-8)


def test_eigenvalues_sorted_descending(toy_data):
    m = Eigenfaces().fit(toy_data)
    ev = m.explained_variance_
    assert np.all(np.diff(ev) <= 1e-9)
    assert np.all(ev >= -1e-9)


def test_explained_variance_ratio_sums_to_one(toy_data):
    m = Eigenfaces().fit(toy_data)
    assert m.cumulative_explained_variance()[-1] == pytest.approx(1.0, abs=1e-8)


def test_max_components_is_bounded_by_rank(toy_data):
    m = Eigenfaces().fit(toy_data)
    n, d = toy_data.shape
    # At most N-1 (mean-centering) and at most D; this toy set is rank <= D.
    assert m.max_components <= min(n - 1, d)
    assert m.max_components >= 5  # the data has 5 genuine latent directions


def test_max_components_is_n_minus_one_when_tall():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((12, 50))  # N < D, full-rank rows
    m = Eigenfaces().fit(X)
    assert m.max_components == 11


def test_transform_shape_and_inverse(toy_data):
    m = Eigenfaces(n_components=8).fit(toy_data)
    Z = m.transform(toy_data, k=8)
    assert Z.shape == (toy_data.shape[0], 8)
    Xhat = m.inverse_transform(Z)
    assert Xhat.shape == toy_data.shape


def test_full_rank_reconstruction_is_exact(toy_data):
    m = Eigenfaces(n_components=None).fit(toy_data)
    Xhat = m.reconstruct(toy_data, k=m.max_components)
    np.testing.assert_allclose(Xhat, toy_data, atol=1e-6)


def test_reconstruction_mse_decreases_with_k(toy_data):
    m = Eigenfaces(n_components=None).fit(toy_data)
    prev = np.inf
    for k in [1, 2, 3, 5, 10, 20, m.max_components]:
        mse = m.reconstruction_mse(toy_data, k=k)
        assert mse <= prev + 1e-12
        prev = mse


def test_projection_is_orthogonal_residual(toy_data):
    """Residual x - x_hat must be orthogonal to every retained component."""
    m = Eigenfaces(n_components=6).fit(toy_data)
    resid = toy_data - m.reconstruct(toy_data, k=6)
    np.testing.assert_allclose(resid @ m.components_[:6].T, 0.0, atol=1e-8)


def test_matches_sklearn_pca():
    sklearn_dec = pytest.importorskip("sklearn.decomposition")
    rng = np.random.default_rng(1)
    X = rng.standard_normal((80, 40)) @ rng.standard_normal((40, 40))

    mine = Eigenfaces(n_components=20).fit(X)
    ref = sklearn_dec.PCA(n_components=20, svd_solver="full").fit(X)

    # Directions match up to sign.
    dots = np.abs(np.sum(mine.components_ * ref.components_, axis=1))
    np.testing.assert_allclose(dots, 1.0, atol=1e-6)
    # Explained-variance ratio matches.
    np.testing.assert_allclose(
        mine.explained_variance_ratio_, ref.explained_variance_ratio_, atol=1e-8
    )
    # Projections match up to per-component sign.
    Zmine, Zref = mine.transform(X, k=20), ref.transform(X)
    np.testing.assert_allclose(np.abs(Zmine), np.abs(Zref), atol=1e-6)


def test_not_fitted_raises():
    with pytest.raises(RuntimeError):
        Eigenfaces().transform(np.zeros((2, 4)))


def test_k_larger_than_rank_is_clipped(toy_data):
    m = Eigenfaces(n_components=10_000).fit(toy_data)
    assert m.components_.shape[0] == m.max_components
