"""Matplotlib helpers for the figures in ``results/figures/``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eigenfaces import Eigenfaces  # noqa: E402


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_eigenfaces(model: Eigenfaces, path, *, n: int = 16) -> Path:
    """Mean face + the first ``n`` eigenfaces in a grid."""
    faces = model.eigenface_images(n)
    cols = 4 if n <= 12 else 5 if n <= 20 else 6
    rows = int(np.ceil((n + 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.1 * rows))
    axes = np.atleast_1d(axes).ravel()
    axes[0].imshow(model.mean_face_image(), cmap="gray")
    axes[0].set_title("Mean face", fontsize=9)
    for i in range(n):
        axes[i + 1].imshow(faces[i], cmap="gray")
        axes[i + 1].set_title(f"Eigenface {i + 1}", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Mean face and top eigenfaces", fontsize=12)
    return _save(fig, path)


def plot_reconstructions(model: Eigenfaces, X: np.ndarray, ks, path, *,
                         n_faces: int = 5, image_shape: tuple[int, int] = (64, 64)) -> Path:
    """Grid: rows = sample faces, columns = original + each k."""
    ks = list(ks)
    n_cols = len(ks) + 1
    fig, axes = plt.subplots(n_faces, n_cols, figsize=(1.8 * n_cols, 1.8 * n_faces))
    axes = np.atleast_2d(axes)
    for r in range(n_faces):
        x = X[r]
        axes[r, 0].imshow(x.reshape(*image_shape), cmap="gray")
        if r == 0:
            axes[r, 0].set_title("Original", fontsize=9)
        for c, k in enumerate(ks, start=1):
            xhat = model.reconstruct(x[None, :], k=k)[0]
            axes[r, c].imshow(xhat.reshape(*image_shape), cmap="gray")
            if r == 0:
                axes[r, c].set_title(f"{k} PCs", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Face reconstruction vs. number of eigenfaces", fontsize=12)
    return _save(fig, path)


def plot_curve(x, y, xlabel, ylabel, title, path, *, marker="o", logx=False,
               hline=None, hline_label=None) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(x, y, marker=marker, label=ylabel)
    if hline is not None:
        ax.axhline(hline, color="crimson", ls="--", lw=1.2,
                   label=hline_label or f"baseline = {hline:.3f}")
        ax.legend()
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_explained_variance(model: Eigenfaces, path, *, mark: list[int] | None = None) -> Path:
    cum = model.cumulative_explained_variance()
    ks = np.arange(1, len(cum) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(ks, cum)
    for thr in (0.8, 0.9, 0.95):
        k_hit = int(np.argmax(cum >= thr)) + 1 if np.any(cum >= thr) else None
        if k_hit:
            ax.axhline(thr, color="gray", ls=":", lw=0.8)
            ax.annotate(f"{int(thr * 100)}% @ k={k_hit}", (k_hit, thr),
                        textcoords="offset points", xytext=(6, -12), fontsize=8)
    ax.set_xlabel("Number of eigenfaces (k)")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("How many dimensions represent an Olivetti face?")
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_confusion_matrix(cm: np.ndarray, path, *, title: str = "Confusion matrix") -> Path:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="viridis")
    ax.set_xlabel("Predicted identity")
    ax.set_ylabel("True identity")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="count")
    return _save(fig, path)


def plot_margin_hist(margin_correct, margin_wrong, path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bins = np.linspace(
        0, float(np.percentile(np.concatenate([margin_correct, margin_wrong]), 99) + 1e-9), 30
    )
    ax.hist(margin_correct, bins=bins, alpha=0.6, label="correct", density=True)
    ax.hist(margin_wrong, bins=bins, alpha=0.6, label="incorrect", density=True)
    ax.set_xlabel(r"Margin $\Delta = d_2 - d_1$ (nearest vs. runner-up identity)")
    ax.set_ylabel("density")
    ax.set_title("Prediction margin: correct vs. incorrect")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_error_examples(test_images, true_ids, pred_ids, wrong_mask,
                        train_images, train_ids, path, *, max_examples: int = 6) -> Path:
    """For each misclassified test face: show it next to a training face of the
    predicted identity, so the confusion is visible."""
    idx = np.where(wrong_mask)[0][:max_examples]
    if idx.size == 0:
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.text(0.5, 0.5, "no misclassified test faces", ha="center", va="center")
        ax.axis("off")
        return _save(fig, path)
    fig, axes = plt.subplots(2, idx.size, figsize=(2.0 * idx.size, 4.2))
    axes = np.atleast_2d(axes)
    for c, i in enumerate(idx):
        axes[0, c].imshow(test_images[i], cmap="gray")
        axes[0, c].set_title(f"true {int(true_ids[i])}", fontsize=9)
        match = np.where(train_ids == pred_ids[i])[0][0]
        axes[1, c].imshow(train_images[match], cmap="gray")
        axes[1, c].set_title(f"pred {int(pred_ids[i])}", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Misclassified test faces (top) vs. predicted identity (bottom)",
                 fontsize=11)
    return _save(fig, path)


def plot_grouped_bars(labels, values, ylabel, title, path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(labels))
    ax.bar(x, values)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for xi, v in zip(x, values):
        ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, path)
