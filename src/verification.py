"""Face verification (1:1) metrics.

Identification asks *"who is this?"*; verification asks *"are these two images
the same person?"* -- a binary decision made by thresholding a similarity
score. The standard operating-point-free summary is the **equal error rate**
(EER): the threshold where the false-accept rate (impostor pairs accepted)
equals the false-reject rate (genuine pairs rejected).

Scores here are *similarities* (higher = more likely the same person).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def make_verification_pairs(
    y: np.ndarray, *, n_pairs: int = 3000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a balanced set of genuine / impostor index pairs.

    Returns ``(idx_a, idx_b, is_genuine)`` with ~``n_pairs`` rows, half genuine
    (same label) and half impostor. Pairs are unordered and de-duplicated.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    by_class = {c: np.where(y == c)[0] for c in np.unique(y)}
    eligible = [c for c, idx in by_class.items() if idx.size >= 2]
    if not eligible:
        raise ValueError("need at least one class with >= 2 samples")
    half = n_pairs // 2

    gen = set()
    guard = 0
    while len(gen) < half and guard < half * 50:
        guard += 1
        c = eligible[rng.integers(len(eligible))]
        i, j = rng.choice(by_class[c], size=2, replace=False)
        gen.add((min(i, j), max(i, j)))

    classes = np.unique(y)
    imp = set()
    guard = 0
    while len(imp) < half and guard < half * 50:
        guard += 1
        ca, cb = rng.choice(classes, size=2, replace=False)
        i = rng.choice(by_class[ca])
        j = rng.choice(by_class[cb])
        imp.add((min(i, j), max(i, j)))

    pairs = [(a, b, 1) for a, b in gen] + [(a, b, 0) for a, b in imp]
    rng.shuffle(pairs)
    arr = np.array(pairs, dtype=np.int64)
    return arr[:, 0], arr[:, 1], arr[:, 2].astype(bool)


def cosine_scores(Z: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> np.ndarray:
    """Cosine similarity between paired rows of an embedding matrix ``Z``."""
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return np.sum(Zn[idx_a] * Zn[idx_b], axis=1)


def negative_euclidean_scores(Z, idx_a, idx_b) -> np.ndarray:
    """Similarity = -distance, for methods without a natural inner product."""
    return -np.linalg.norm(Z[idx_a] - Z[idx_b], axis=1)


@dataclass
class VerificationResult:
    eer: float
    eer_threshold: float
    auc: float
    far: np.ndarray          # sweep, ascending threshold
    tar: np.ndarray          # = 1 - frr
    thresholds: np.ndarray

    def tar_at_far(self, target: float) -> float:
        """Best genuine-accept rate achievable at a false-accept rate <= target."""
        mask = self.far <= target + 1e-12
        return float(self.tar[mask].max()) if mask.any() else 0.0


def _roc_auc(gen: np.ndarray, imp: np.ndarray) -> float:
    """Tie-aware ROC AUC = P(gen > imp) via the Mann-Whitney U statistic."""
    alls = np.concatenate([gen, imp])
    order = np.argsort(alls, kind="mergesort")
    ranks = np.empty(alls.size, dtype=np.float64)
    ranks[order] = np.arange(1, alls.size + 1)
    s = alls[order]
    i = 0
    while i < s.size:  # average ranks within tie groups
        j = i
        while j < s.size and s[j] == s[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = ranks[order[i:j]].mean()
        i = j
    r_gen = ranks[: gen.size].sum()
    return float((r_gen - gen.size * (gen.size + 1) / 2.0) / (gen.size * imp.size))


def verification_metrics(scores: np.ndarray, is_genuine: np.ndarray) -> VerificationResult:
    scores = np.asarray(scores, dtype=np.float64)
    is_genuine = np.asarray(is_genuine, dtype=bool)
    gen = scores[is_genuine]
    imp = scores[~is_genuine]

    thr = np.unique(np.concatenate([scores, [scores.min() - 1, scores.max() + 1]]))
    thr.sort()
    # accept when score >= threshold
    far = np.array([(imp >= t).mean() for t in thr])
    frr = np.array([(gen < t).mean() for t in thr])
    tar = 1.0 - frr

    # EER: where |far - frr| is minimal.
    i = int(np.argmin(np.abs(far - frr)))
    eer = float((far[i] + frr[i]) / 2.0)

    return VerificationResult(
        eer=eer, eer_threshold=float(thr[i]), auc=_roc_auc(gen, imp),
        far=far, tar=tar, thresholds=thr,
    )
