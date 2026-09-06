"""One-time fetch of the LFW (funneled) dataset into scikit-learn's cache.

LFW is ~200 MB and is deliberately **not vendored** in this repo. Run this
once; afterwards ``data.load_lfw()`` works fully offline.

    python scripts/fetch_lfw.py

It downloads the archive + metadata with ``curl`` (which uses the system trust
store, unlike this machine's Python) into ``~/scikit_learn_data/lfw_home/`` and
then triggers scikit-learn to build its own cache.
"""

import subprocess
import sys
import tarfile
from pathlib import Path

LFW_HOME = Path.home() / "scikit_learn_data" / "lfw_home"
FILES = {
    "pairsDevTrain.txt": "https://ndownloader.figshare.com/files/5976012",
    "pairsDevTest.txt": "https://ndownloader.figshare.com/files/5976009",
    "pairs.txt": "https://ndownloader.figshare.com/files/5976006",
}
FUNNELED_URL = "https://ndownloader.figshare.com/files/5976015"


def _curl(url: str, dest: Path) -> None:
    print(f"  downloading {dest.name} ...", flush=True)
    subprocess.run(["curl", "-fsSL", "-o", str(dest), url], check=True)


def main() -> None:
    LFW_HOME.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = LFW_HOME / name
        if not target.exists():
            _curl(url, target)

    if not (LFW_HOME / "lfw_funneled").is_dir():
        archive = LFW_HOME / "lfw-funneled.tgz"
        if not archive.exists():
            print("  downloading lfw-funneled.tgz (~200 MB) ...", flush=True)
            _curl(FUNNELED_URL, archive)
        print("  extracting ...", flush=True)
        with tarfile.open(archive, "r:gz") as fp:
            fp.extractall(LFW_HOME)
        archive.unlink()

    print("building scikit-learn cache ...", flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from data import load_lfw

    ds = load_lfw(download_if_missing=False)
    print(f"done: {ds.X.shape[0]} images, {ds.n_classes} identities, "
          f"{ds.image_shape[0]}x{ds.image_shape[1]} px")


if __name__ == "__main__":
    main()
