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
        self.image_shape: tuple[int, int] | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, *, image_shape: tuple[int, int] | None = None) -> "Eigenfaces":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"expected 2-D (n_samples, n_features), got {X.shape}")
        n_samples, n_features = X.shape

        if image_shape is not None:
            self.image_shape = tuple(image_shape)
        else:
            side = int(round(n_features**0.5))
            self.image_shape = (side, side) if side * side == n_features else None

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
    def _component_slice(self, k: int | None, drop_first: int) -> slice:
        k = self._resolve_k(k if k is not None else self._n_fitted())
        if drop_first < 0:
            raise ValueError("drop_first must be >= 0")
        if drop_first >= k:
            raise ValueError(f"drop_first ({drop_first}) must be < k ({k})")
        return slice(drop_first, k)

    def transform(
        self,
        X: np.ndarray,
        k: int | None = None,
        *,
        drop_first: int = 0,
        whiten: bool = False,
    ) -> np.ndarray:
        """Project faces into the eigenspace: ``z = U^T (x - mu)``.

        Parameters
        ----------
        k:
            Keep components ``1 .. k`` (default: all fitted).
        drop_first:
            Discard the leading ``drop_first`` components (they mostly encode
            illumination). The result then has ``k - drop_first`` columns.
        whiten:
            Divide each coordinate by ``sqrt(explained_variance_)`` so every
            retained direction has unit variance. Whitened coordinates + a
            cosine metric is the classic strong eigenface baseline.
        """
        self._check_fitted()
        X = np.asarray(X, dtype=np.float64)
        sl = self._component_slice(k, drop_first)
        Z = (X - self.mean_) @ self.components_[sl].T
        if whiten:
            Z = Z / np.sqrt(self.explained_variance_[sl])
        return Z

    def inverse_transform(
        self, Z: np.ndarray, *, drop_first: int = 0, whiten: bool = False
    ) -> np.ndarray:
        """Lift eigenspace coordinates back to image space:
        ``x_hat = mu + U z``. ``drop_first`` / ``whiten`` must match the
        :meth:`transform` call that produced ``Z``."""
        self._check_fitted()
        Z = np.asarray(Z, dtype=np.float64)
        k = drop_first + Z.shape[1]
        if k > self.components_.shape[0]:
            raise ValueError(
                f"Z maps to component {k} but the model only has "
                f"{self.components_.shape[0]} components"
            )
        sl = slice(drop_first, k)
        if whiten:
            Z = Z * np.sqrt(self.explained_variance_[sl])
        return self.mean_ + Z @ self.components_[sl]

    def reconstruct(
        self, X: np.ndarray, k: int | None = None, *, drop_first: int = 0
    ) -> np.ndarray:
        """Round-trip faces through components ``drop_first+1 .. k``."""
        return self.inverse_transform(
            self.transform(X, k=k, drop_first=drop_first), drop_first=drop_first
        )

    def distance_from_face_space(
        self, X: np.ndarray, k: int | None = None
    ) -> np.ndarray:
        """DFFS: L2 norm of the residual ``x - x_hat`` after projecting onto
        the top ``k`` eigenfaces. Large for images that are not faces / not
        like the training faces -> a novelty score for open-set recognition."""
        X = np.asarray(X, dtype=np.float64)
        resid = X - self.reconstruct(X, k=k)
        return np.linalg.norm(resid, axis=1)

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

    def _shape(self) -> tuple[int, int]:
        if self.image_shape is None:
            raise ValueError(
                "image_shape is unknown; pass image_shape=(H, W) to fit()"
            )
        return self.image_shape

    def eigenface_images(self, n: int | None = None) -> np.ndarray:
        """Return the first ``n`` eigenfaces reshaped to ``(n, H, W)``."""
        self._check_fitted()
        n = self.components_.shape[0] if n is None else n
        return self.components_[:n].reshape(-1, *self._shape())

    def mean_face_image(self) -> np.ndarray:
        self._check_fitted()
        return self.mean_.reshape(*self._shape())

    def _n_fitted(self) -> int:
        return self.components_.shape[0]

    def _check_fitted(self) -> None:
        if self.components_ is None or self.mean_ is None:
            raise RuntimeError("Eigenfaces model is not fitted; call .fit(X) first")
