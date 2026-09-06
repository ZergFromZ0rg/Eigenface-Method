"""Fisherfaces = PCA followed by Linear Discriminant Analysis (Belhumeur,
Hespanha & Kriegman, 1997), implemented with NumPy.

PCA finds directions of maximum *total* variance, which need not be the
directions that separate identities (they are often dominated by lighting and
expression). LDA instead maximises the ratio of between-class to within-class
scatter. Because the within-class scatter matrix ``S_w`` is singular when the
data has more dimensions than ``N - c`` samples-minus-classes, the images are
first projected to (at most) ``N - c`` PCA dimensions, where ``S_w`` is
invertible; LDA then runs in that subspace and yields at most ``c - 1``
discriminant axes.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from eigenfaces import Eigenfaces

_RIDGE = 1e-6


class Fisherfaces:
    """PCA -> LDA projection for face recognition.

    Parameters
    ----------
    n_pca:
        PCA dimensionality before LDA. Defaults to ``N - c`` (the largest
        value that keeps ``S_w`` non-singular).
    n_components:
        Number of discriminant axes to keep (``<= c - 1``). ``None`` keeps all.
    """

    def __init__(self, n_pca: int | None = None, n_components: int | None = None):
        self.n_pca = n_pca
        self.n_components = n_components
        self.pca: Eigenfaces | None = None
        self.scalings_: np.ndarray | None = None   # (n_pca, n_components) LDA axes in PCA space
        self.components_: np.ndarray | None = None  # (n_components, D) fisherfaces in image space
        self.discriminant_ratios_: np.ndarray | None = None

    def fit(
        self, X: np.ndarray, y: np.ndarray, *, image_shape: tuple[int, int] | None = None
    ) -> "Fisherfaces":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        classes = np.unique(y)
        n_samples = X.shape[0]
        c = classes.size

        max_pca = min(n_samples - c, Eigenfaces(None).fit(X).max_components)
        n_pca = max_pca if self.n_pca is None else min(self.n_pca, max_pca)
        self.pca = Eigenfaces(n_components=n_pca).fit(X, image_shape=image_shape)
        Z = self.pca.transform(X, k=n_pca)  # (N, n_pca), already ~zero-mean

        # Within- and between-class scatter in PCA space.
        global_mean = Z.mean(axis=0)
        s_w = np.zeros((n_pca, n_pca))
        s_b = np.zeros((n_pca, n_pca))
        for cls in classes:
            Zc = Z[y == cls]
            mc = Zc.mean(axis=0)
            dc = Zc - mc
            s_w += dc.T @ dc
            diff = (mc - global_mean)[:, None]
            s_b += Zc.shape[0] * (diff @ diff.T)
        s_w += _RIDGE * np.eye(n_pca)

        # Generalised symmetric eigenproblem  S_b w = lambda S_w w.
        eigvals, eigvecs = eigh(s_b, s_w)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        n_keep = c - 1
        if self.n_components is not None:
            n_keep = min(n_keep, self.n_components)
        W_lda = eigvecs[:, :n_keep]
        W_lda = W_lda / np.linalg.norm(W_lda, axis=0)

        self.scalings_ = W_lda
        self.discriminant_ratios_ = eigvals[:n_keep]
        # Compose the two linear maps: image space -> PCA space -> LDA space.
        self.components_ = (W_lda.T @ self.pca.components_[:n_pca])
        return self

    def transform(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        self._check_fitted()
        X = np.asarray(X, dtype=np.float64)
        k = self.components_.shape[0] if k is None else min(k, self.components_.shape[0])
        return (X - self.pca.mean_) @ self.components_[:k].T

    @property
    def max_components(self) -> int:
        self._check_fitted()
        return self.components_.shape[0]

    def fisherface_images(self, n: int | None = None) -> np.ndarray:
        self._check_fitted()
        n = self.components_.shape[0] if n is None else n
        comps = self.components_[:n]
        # Normalise per-row purely for display contrast.
        comps = comps / np.linalg.norm(comps, axis=1, keepdims=True)
        return comps.reshape(-1, *self.pca._shape())

    def _check_fitted(self) -> None:
        if self.components_ is None:
            raise RuntimeError("Fisherfaces model is not fitted; call .fit(X, y)")
