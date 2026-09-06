"""Load and split the Olivetti faces dataset.

The Olivetti (AT&T) dataset has 400 grayscale images: 40 people, 10 images
each, 64x64 pixels, pixel values scaled to [0, 1]. Each image is stored as a
4096-dimensional row vector.

A copy of scikit-learn's cache file (``olivetti_py3.pkz``) is vendored in
``data/`` so the project runs fully offline and reproducibly. Set the
environment variable ``EIGENFACES_DATA_HOME`` to override the location, or call
``load_olivetti(data_home=...)``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
VENDORED_DATA_HOME = REPO_ROOT / "data"

IMAGE_SHAPE = (64, 64)
N_PIXELS = 64 * 64
N_PEOPLE = 40
N_IMAGES_PER_PERSON = 10


@dataclass
class FaceDataset:
    """A container for a face partition."""

    X: np.ndarray  # (n_samples, 4096) float64, values in [0, 1]
    y: np.ndarray  # (n_samples,) int, person id in [0, 39]

    def __len__(self) -> int:
        return self.X.shape[0]

    @property
    def images(self) -> np.ndarray:
        """Return X reshaped to (n_samples, 64, 64) for plotting."""
        return self.X.reshape(-1, *IMAGE_SHAPE)


@dataclass
class Split:
    """A train / validation / test split of the dataset."""

    train: FaceDataset
    val: FaceDataset
    test: FaceDataset


def _resolve_data_home(data_home: str | os.PathLike | None) -> str:
    if data_home is not None:
        return str(data_home)
    env = os.environ.get("EIGENFACES_DATA_HOME")
    if env:
        return env
    if (VENDORED_DATA_HOME / "olivetti_py3.pkz").exists():
        return str(VENDORED_DATA_HOME)
    # Fall back to sklearn's default (~/scikit_learn_data), which may download.
    return None  # type: ignore[return-value]


def load_olivetti(
    data_home: str | os.PathLike | None = None,
    *,
    download_if_missing: bool = False,
) -> FaceDataset:
    """Load the full Olivetti dataset as a :class:`FaceDataset`.

    Parameters
    ----------
    data_home:
        Directory holding ``olivetti_py3.pkz``. Defaults to the vendored copy.
    download_if_missing:
        If the cache is absent, allow scikit-learn to download it (needs
        network access). Off by default so runs stay deterministic.
    """
    from sklearn.datasets import fetch_olivetti_faces

    resolved = _resolve_data_home(data_home)
    bunch = fetch_olivetti_faces(
        data_home=resolved,
        shuffle=False,
        download_if_missing=download_if_missing,
    )
    X = np.asarray(bunch.data, dtype=np.float64)
    y = np.asarray(bunch.target, dtype=np.int64)
    assert X.shape == (400, N_PIXELS), X.shape
    assert y.shape == (400,)
    return FaceDataset(X=X, y=y)


def stratified_split(
    dataset: FaceDataset,
    *,
    n_train: int = 7,
    n_val: int = 1,
    n_test: int = 2,
    seed: int = 0,
) -> Split:
    """Split *per person* so every identity appears in every partition.

    Olivetti has exactly 10 images per person. ``n_train + n_val + n_test``
    must equal 10. For each person the 10 images are shuffled with a
    per-person RNG derived from ``seed`` and sliced into the three partitions,
    which guarantees no image appears in more than one partition (no leakage).
    """
    if n_train + n_val + n_test != N_IMAGES_PER_PERSON:
        raise ValueError(
            f"n_train + n_val + n_test must be {N_IMAGES_PER_PERSON}, "
            f"got {n_train + n_val + n_test}"
        )

    rng = np.random.default_rng(seed)
    idx_train: list[int] = []
    idx_val: list[int] = []
    idx_test: list[int] = []

    for person in range(N_PEOPLE):
        person_idx = np.where(dataset.y == person)[0]
        if person_idx.size != N_IMAGES_PER_PERSON:
            raise ValueError(
                f"person {person} has {person_idx.size} images, expected "
                f"{N_IMAGES_PER_PERSON}"
            )
        perm = rng.permutation(person_idx)
        idx_train.extend(perm[:n_train].tolist())
        idx_val.extend(perm[n_train : n_train + n_val].tolist())
        idx_test.extend(perm[n_train + n_val :].tolist())

    def take(indices: list[int]) -> FaceDataset:
        indices = np.array(sorted(indices), dtype=np.int64)
        return FaceDataset(X=dataset.X[indices].copy(), y=dataset.y[indices].copy())

    split = Split(train=take(idx_train), val=take(idx_val), test=take(idx_test))

    # Sanity: partitions are disjoint and cover everything.
    all_idx = set(idx_train) | set(idx_val) | set(idx_test)
    assert len(all_idx) == len(dataset), "split lost or duplicated samples"
    assert not (set(idx_train) & set(idx_val))
    assert not (set(idx_train) & set(idx_test))
    assert not (set(idx_val) & set(idx_test))
    return split


def train_test_split_faces(
    dataset: FaceDataset, *, n_test: int = 3, seed: int = 0
) -> tuple[FaceDataset, FaceDataset]:
    """Simple stratified train/test split (no validation partition)."""
    split = stratified_split(
        dataset,
        n_train=N_IMAGES_PER_PERSON - n_test,
        n_val=0,
        n_test=n_test,
        seed=seed,
    )
    return split.train, split.test
