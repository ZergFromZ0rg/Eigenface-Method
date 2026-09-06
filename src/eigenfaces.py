"""Eigenfaces = PCA on face images, implemented directly with NumPy.

The only linear-algebra primitive borrowed from a library is the symmetric
eigensolver ``numpy.linalg.eigh`` (we are demonstrating the ML/statistics
algorithm, not reimplementing LAPACK).

The "small covariance" trick
----------------------------
For ``N`` centered images stacked as rows of ``Xc`` (shape ``N x D`` with
``D = 4096``) the sample covariance is ``C = (1/N) Xc.T @ Xc`` (``D x D``),
which is huge. Its non-zero eigen-structure is shared with the far smaller
Gram matrix ``C' = (1/N) Xc @ Xc.T`` (``N x N``): if ``C' v = lambda v`` then
``u = Xc.T @ v`` satisfies ``C u = lambda u``. We solve the ``N x N`` problem
and map the eigenvectors back into the 4096-d image space, then normalise
them to unit length. Those unit vectors are the *eigenfaces*.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


class Eigenfaces:
    """PCA face model.

    Parameters
    ----------
    n_components:
        Number of eigenfaces to keep. ``None`` keeps all non-trivial
        components (``rank <= N - 1`` after mean-centering).

    Attributes
    ----------
    mean_ : (D,)
        The mean face.
    components_ : (n_components, D)
        Eigenfaces as rows, ordered by descending explained variance, each
        L2-normalised.
    explained_variance_ : (n_components,)
        Variance captured by each component (eigenvalues of ``C``).
    explained_variance_ratio_ : (n_components,)
        ``explained_variance_`` divided by the total variance of the
        (centered) training data.
    """

    def __init__(self, n_components: int | None = None):
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self._max_components: int | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray) -> "Eigenfaces":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"expected 2-D (n_samples, n_features), got {X.shape}")
        n_samples, n_features = X.shape

        # Step 1 -- mean face and centering.
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_

        # Total variance = trace(C) = (1/N) * sum of squared centered entries.
        # Used as the denominator for explained_variance_ratio_.
        total_variance = float(np.sum(Xc**2) / n_samples)

        # Step 2 -- small N x N Gram matrix  C' = (1/N) Xc Xc^T.
        gram = (Xc @ Xc.T) / n_samples

        # Step 3 -- eigdecomposition of the symmetric Gram matrix.
        # eigh returns ascending eigenvalues; flip to descending.
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        # Mean-centering removes one degree of freedom, so at most N-1
        # components carry real signal. Drop numerically-zero eigenvalues.
        keep = eigvals > _EPS * max(eigvals[0], 1.0)
        keep[n_samples - 1 :] = False  # never more than N-1
        eigvals = eigvals[keep]
        eigvecs = eigvecs[:, keep]
        self._max_components = eigvals.shape[0]

        # Step 4 -- map Gram eigenvectors into image space: u_i = Xc^T v_i.
        components = Xc.T @ eigvecs  # (D, k)
        # Step 5 -- normalise each eigenface to unit L2 norm.
        norms = np.linalg.norm(components, axis=0)
        norms[norms < _EPS] = 1.0
        components = (components / norms).T  # (k, D), rows are eigenfaces

        k = self._resolve_k(self.n_components)
        self.components_ = np.ascontiguousarray(components[:k])
        self.explained_variance_ = eigvals[:k].copy()
        self.explained_variance_ratio_ = eigvals[:k] / total_variance
        return self

    def _resolve_k(self, k: int | None) -> int:
        if self._max_components is None:
            raise RuntimeError("model is not fitted")
        if k is None:
            return self._max_components
        if k < 1:
            raise ValueError("n_components must be >= 1")
        return min(k, self._max_components)

    # ------------------------------------------------------- project / lift
    def transform(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        """Project faces into the eigenspace: ``z = U_k^T (x - mu)``.

        Returns an array of shape ``(n_samples, k)``.
        """
        self._check_fitted()
        X = np.asarray(X, dtype=np.float64)
        k = self._resolve_k(k if k is not None else self._n_fitted())
        return (X - self.mean_) @ self.components_[:k].T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Lift eigenspace coordinates back to image space:
        ``x_hat = mu + U_k z`` where ``k`` is inferred from ``Z``."""
        self._check_fitted()
        Z = np.asarray(Z, dtype=np.float64)
        k = Z.shape[1]
        if k > self.components_.shape[0]:
            raise ValueError(
                f"Z has {k} columns but the model only has "
                f"{self.components_.shape[0]} components"
            )
        return self.mean_ + Z @ self.components_[:k]

    def reconstruct(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        """Round-trip faces through ``k`` eigenfaces."""
        return self.inverse_transform(self.transform(X, k=k))

    # ------------------------------------------------------------- metrics
    def reconstruction_mse(self, X: np.ndarray, k: int | None = None) -> float:
        """Mean squared reconstruction error, averaged over pixels & samples.

        ``MSE = mean_i mean_pixels (x_i - x_hat_i)^2``.
        """
        X = np.asarray(X, dtype=np.float64)
        Xhat = self.reconstruct(X, k=k)
        return float(np.mean((X - Xhat) ** 2))

    def cumulative_explained_variance(self) -> np.ndarray:
        """``EV(k) = sum_{i<=k} lambda_i / sum_all lambda`` for k = 1..n."""
        self._check_fitted()
        return np.cumsum(self.explained_variance_ratio_)

    # ---------------------------------------------------------------- utils
    @property
    def max_components(self) -> int:
        self._check_fitted()
        return self._max_components

    def eigenface_images(self, n: int | None = None) -> np.ndarray:
        """Return the first ``n`` eigenfaces reshaped to ``(n, 64, 64)``."""
        self._check_fitted()
        n = self.components_.shape[0] if n is None else n
        return self.components_[:n].reshape(-1, 64, 64)

    def mean_face_image(self) -> np.ndarray:
        self._check_fitted()
        return self.mean_.reshape(64, 64)

    def _n_fitted(self) -> int:
        return self.components_.shape[0]

    def _check_fitted(self) -> None:
        if self.components_ is None or self.mean_ is None:
            raise RuntimeError("Eigenfaces model is not fitted; call .fit(X) first")
