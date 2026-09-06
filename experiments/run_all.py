"""Run every experiment in order and regenerate all figures + CSVs."""

import _bootstrap  # noqa: F401

import alignment_ablation
import classifier_comparison
import component_sweep
import drop_leading
import lfw_recognition
import open_set
import pca_vs_lda
import pca_vs_raw
import reconstruction
import repeated_cv
import sklearn_parity
import verification_eer


def main() -> None:
    always = [
        ("sklearn_parity", sklearn_parity),
        ("reconstruction", reconstruction),
        ("component_sweep", component_sweep),
        ("classifier_comparison", classifier_comparison),
        ("pca_vs_raw", pca_vs_raw),
        ("pca_vs_lda", pca_vs_lda),
        ("drop_leading", drop_leading),
        ("open_set", open_set),
        ("repeated_cv", repeated_cv),
        ("verification_eer", verification_eer),
        ("alignment_ablation", alignment_ablation),
        ("lfw_recognition", lfw_recognition),  # skips itself if LFW is absent
    ]
    for name, mod in always:
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
        try:
            mod.main()
        except FileNotFoundError as exc:
            print(f"[skipped {name}: {exc}]")
        except Exception as exc:  # noqa: BLE001
            if "lfw" in str(exc).lower() or name == "lfw_recognition":
                print(f"[skipped {name}: LFW not available — run scripts/fetch_lfw.py]")
            else:
                raise


if __name__ == "__main__":
    main()
