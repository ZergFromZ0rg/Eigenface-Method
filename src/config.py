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
