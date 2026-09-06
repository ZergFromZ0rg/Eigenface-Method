"""Run every experiment in order and regenerate all figures + CSVs."""

import _bootstrap  # noqa: F401

import classifier_comparison
import component_sweep
import drop_leading
import open_set
import pca_vs_lda
import pca_vs_raw
import reconstruction
import repeated_cv
import sklearn_parity


def main() -> None:
    for name, mod in [
        ("sklearn_parity", sklearn_parity),
        ("reconstruction", reconstruction),
        ("component_sweep", component_sweep),
        ("classifier_comparison", classifier_comparison),
        ("pca_vs_raw", pca_vs_raw),
        ("pca_vs_lda", pca_vs_lda),
        ("drop_leading", drop_leading),
        ("open_set", open_set),
        ("repeated_cv", repeated_cv),
    ]:
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
        mod.main()


if __name__ == "__main__":
    main()
