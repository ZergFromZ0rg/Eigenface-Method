"""Shared experiment configuration (single source of truth for reproducibility)."""

SEED = 0

# Per-person split of the 10 Olivetti images (must sum to 10).
N_TRAIN = 7
N_VAL = 1
N_TEST = 2

# Primary component grid for the sweeps.
K_GRID = [2, 5, 10, 20, 40, 60, 80, 120, 160, 200]

# k used whenever a single "good" operating point is needed.
DEFAULT_K = 80

# Reconstruction showcase.
RECON_KS = [5, 10, 20, 40, 80]

# Repeated stratified k-fold CV (error bars). 10 images/person -> n_splits | 10.
CV_SPLITS = 5
CV_REPEATS = 20

# "Drop leading components" experiment: keep DROP_TOTAL_K components, discard
# the first m for m in DROP_RANGE.
DROP_TOTAL_K = 50
DROP_RANGE = list(range(0, 13))

# Open-set recognition: enrol N_GALLERY_IDS identities, treat the rest as
# unknown probes that should be rejected.
N_GALLERY_IDS = 30
N_GALLERY_TRAIN = 7
OPEN_SET_K = 100

# Verification (1:1): subject-disjoint model-fit / pair-evaluation split.
VERIFY_FRAC_FIT = 0.5
VERIFY_N_PAIRS = 6000
VERIFY_K = 150

# LFW: skewed, in-the-wild faces (needs `python scripts/fetch_lfw.py` once).
LFW_MIN_FACES = 20
LFW_RESIZE = 0.5
LFW_TRAIN_FRAC = 0.6

# Alignment ablation: perturb probe images only (gallery stays clean).
ALIGN_K = 100
