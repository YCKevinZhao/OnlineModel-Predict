from __future__ import annotations

import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = "models"
RESULTS_DIR = "results"

SMILES_COLUMN = "smiles"
SOLVENT_COLUMN = "solvent"
PROPERTIES = ["plqy", "emi", "em", "abs"]
MAIN_MODEL_TARGET_ORDER = ["abs", "emi", "plqy", "em"]
RANDOM_SEED = 42

# model_interface.py can use this if a checkpoint needs an external MORE file.
CV_MORE_WEIGHT_PATH = os.path.join(BASE_DIR, "MORE.pth")

# Distribution/OOD features for AE model.
FINGERPRINT_RADIUS = 2
FINGERPRINT_NBITS = 2048
DESCRIPTOR_PCA_COMPONENTS = 50
LOCAL_DENSITY_RADIUS = 0.4
SOLVENT_ECFP_RADIUS = 2
SOLVENT_ECFP_NBITS = 256
SOLUTE_ECFP_RADIUS = 2
SOLUTE_ECFP_NBITS = 512
USE_SOLVENT_FEATURES = True

# No OOF in this version; the default AE model is fitted from 5 Scaffold checkpoints.
USE_ENSEMBLE_VARIANCE_FEATURE = False

# AE target: log(|prediction - true| + epsilon).
ERROR_EPSILON_BY_PROPERTY = {
    "abs": 1.0,
    "emi": 1.0,
    "em": 0.01,
    "plqy": 0.005,
}

# Smooth sample weights. Below floor -> weight 0; over floor + width -> weight 1.
ERROR_LOSS_FLOOR_BY_PROPERTY = {
    "abs": 1.0,
    "emi": 1.0,
    "em": 0.01,
    "plqy": 0.005,
}
ERROR_LOSS_SMOOTH_WIDTH_BY_PROPERTY = {
    "abs": 4.0,
    "emi": 4.0,
    "em": 0.04,
    "plqy": 0.015,
}

ERROR_RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}
ERROR_MODEL_MIN_SAMPLES = 20

# AE feature extraction parallelism.
# Threading avoids repeatedly copying the large RDKit/sklearn reference cache.
# Override from the command line with:
#   python 01_generate_offline_features.py --split random --feature_n_jobs 12
AE_FEATURE_N_JOBS = max(1, min(8, (os.cpu_count() or 2) - 1))
AE_FEATURE_BACKEND = "threading"
AE_FEATURE_CHUNK_SIZE = 512
