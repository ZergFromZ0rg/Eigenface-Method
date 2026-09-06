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

    X: np.ndarray  # (n_samples, n_pixels) float64, values in [0, 1]
    y: np.ndarray  # (n_samples,) int, person id
    image_shape: tuple[int, int] = IMAGE_SHAPE

    def __len__(self) -> int:
        return self.X.shape[0]

    @property
    def images(self) -> np.ndarray:
        """Return X reshaped to (n_samples, H, W) for plotting."""
        return self.X.reshape(-1, *self.image_shape)

    @property
    def n_classes(self) -> int:
        return int(np.unique(self.y).size)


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
    return FaceDataset(X=X, y=y, image_shape=IMAGE_SHAPE)


def load_lfw(
    *,
    min_faces_per_person: int = 20,
    resize: float = 0.5,
    data_home: str | os.PathLike | None = None,
    download_if_missing: bool = False,
) -> FaceDataset:
    """Load Labeled Faces in the Wild (funneled) as a :class:`FaceDataset`.

    Unlike Olivetti, LFW is *in the wild*: varied pose, expression, lighting and
    background, and a very skewed class distribution. It is **not vendored**
    (~200 MB); run ``python scripts/fetch_lfw.py`` once, or pass
    ``download_if_missing=True`` (needs network).

    ``min_faces_per_person=20, resize=0.5`` -> ~3000 images, 62 identities,
    62x47 pixels.
    """
    from sklearn.datasets import fetch_lfw_people

    bunch = fetch_lfw_people(
        data_home=None if data_home is None else str(data_home),
        min_faces_per_person=min_faces_per_person,
        resize=resize,
        color=False,
        download_if_missing=download_if_missing,
    )
    h, w = bunch.images.shape[1:3]
    X = np.asarray(bunch.data, dtype=np.float64)
    X = X / X.max()  # PIL gives 0..255; scale to [0, 1] like Olivetti
    y = np.asarray(bunch.target, dtype=np.int64)
    return FaceDataset(X=X, y=y, image_shape=(int(h), int(w)))


def subject_disjoint_split(
    dataset: FaceDataset, *, frac_fit: float = 0.5, seed: int = 0
) -> tuple[FaceDataset, FaceDataset]:
    """Split by *identity* so the two parts share no people.

    Used for verification: the model (PCA / LDA) is learned on ``fit`` and
    evaluated on genuine/impostor pairs drawn from ``eval`` identities it has
    never seen -- the standard open-set verification protocol.
    """
    rng = np.random.default_rng(seed)
    people = np.unique(dataset.y)
    perm = rng.permutation(people)
    n_fit = max(1, int(round(frac_fit * people.size)))
    fit_ids = set(perm[:n_fit].tolist())

    fit_mask = np.array([yy in fit_ids for yy in dataset.y])
    def take(mask):
        return FaceDataset(dataset.X[mask].copy(), dataset.y[mask].copy(),
                           image_shape=dataset.image_shape)
    return take(fit_mask), take(~fit_mask)


def stratified_fraction_split(
    dataset: FaceDataset, *, train_frac: float = 0.6, seed: int = 0
) -> tuple[FaceDataset, FaceDataset]:
    """Per-class fractional train/test split for datasets with uneven class
    counts (e.g. LFW). Every class with >= 2 images appears in both parts."""
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for cls in np.unique(dataset.y):
        idx = rng.permutation(np.where(dataset.y == cls)[0])
        n_tr = max(1, int(round(train_frac * idx.size)))
        n_tr = min(n_tr, idx.size - 1) if idx.size > 1 else idx.size
        tr.extend(idx[:n_tr].tolist())
        te.extend(idx[n_tr:].tolist())
    def take(indices):
        indices = np.array(sorted(indices), dtype=np.int64)
        return FaceDataset(dataset.X[indices].copy(), dataset.y[indices].copy(),
                           image_shape=dataset.image_shape)
    return take(tr), take(te)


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
        return FaceDataset(dataset.X[indices].copy(), dataset.y[indices].copy(),
                           image_shape=dataset.image_shape)

    split = Split(train=take(idx_train), val=take(idx_val), test=take(idx_test))

    # Sanity: partitions are disjoint and cover everything.
    all_idx = set(idx_train) | set(idx_val) | set(idx_test)
    assert len(all_idx) == len(dataset), "split lost or duplicated samples"
    assert not (set(idx_train) & set(idx_val))
    assert not (set(idx_train) & set(idx_test))
    assert not (set(idx_val) & set(idx_test))
    return split


def repeated_stratified_folds(
    dataset: FaceDataset,
    *,
    n_splits: int = 5,
    n_repeats: int = 20,
    seed: int = 0,
):
    """Yield ``(train, test)`` :class:`FaceDataset` pairs for repeated
    stratified k-fold CV.

    Each person's ``N_IMAGES_PER_PERSON`` images are shuffled (per repeat) and
    cut into ``n_splits`` folds, so every fold has the same per-person count
    and no image is ever in both train and test. Total pairs =
    ``n_splits * n_repeats``.
    """
    if N_IMAGES_PER_PERSON % n_splits != 0:
        raise ValueError(
            f"n_splits must divide {N_IMAGES_PER_PERSON} (got {n_splits})"
        )
    people = np.unique(dataset.y)
    for repeat in range(n_repeats):
        rng = np.random.default_rng((seed, repeat))
        # For each person, an array of fold assignments over their images.
        fold_of: dict[int, np.ndarray] = {}
        for person in people:
            idx = np.where(dataset.y == person)[0]
            perm = rng.permutation(idx)
            fold_of[int(person)] = np.array_split(perm, n_splits)
        for fold in range(n_splits):
            test_idx = np.concatenate([fold_of[int(p)][fold] for p in people])
            test_set = set(test_idx.tolist())
            train_idx = np.array(
                [i for i in range(len(dataset)) if i not in test_set], dtype=np.int64
            )
            yield (
                FaceDataset(dataset.X[train_idx].copy(), dataset.y[train_idx].copy(),
                            image_shape=dataset.image_shape),
                FaceDataset(dataset.X[test_idx].copy(), dataset.y[test_idx].copy(),
                            image_shape=dataset.image_shape),
            )


@dataclass
class OpenSetSplit:
    """Gallery (enrolled identities) + probes labelled known / unknown."""

    gallery: FaceDataset            # training images of enrolled identities
    known_probes: FaceDataset       # held-out images of enrolled identities
    unknown_probes: FaceDataset     # images of identities never enrolled
    gallery_ids: np.ndarray
    unknown_ids: np.ndarray


def open_set_split(
    dataset: FaceDataset,
    *,
    n_gallery_ids: int = 30,
    n_gallery_train: int = 7,
    seed: int = 0,
) -> OpenSetSplit:
    """Partition identities into *enrolled* and *unknown*.

    ``n_gallery_ids`` identities are enrolled: ``n_gallery_train`` of their
    images go in the gallery, the rest become known probes. Every image of the
    remaining identities becomes an unknown probe (should be rejected).
    """
    rng = np.random.default_rng(seed)
    people = np.unique(dataset.y)
    perm = rng.permutation(people)
    gallery_ids = np.sort(perm[:n_gallery_ids])
    unknown_ids = np.sort(perm[n_gallery_ids:])

    g_idx, kp_idx, up_idx = [], [], []
    for person in people:
        idx = rng.permutation(np.where(dataset.y == person)[0])
        if person in gallery_ids:
            g_idx.extend(idx[:n_gallery_train].tolist())
            kp_idx.extend(idx[n_gallery_train:].tolist())
        else:
            up_idx.extend(idx.tolist())

    def take(indices):
        indices = np.array(sorted(indices), dtype=np.int64)
        return FaceDataset(dataset.X[indices].copy(), dataset.y[indices].copy(),
                           image_shape=dataset.image_shape)

    return OpenSetSplit(
        gallery=take(g_idx),
        known_probes=take(kp_idx),
        unknown_probes=take(up_idx),
        gallery_ids=gallery_ids,
        unknown_ids=unknown_ids,
    )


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
