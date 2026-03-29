# config.py
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.environ.get("GALAXY_SPEC_ROOT", _THIS_DIR)

DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
FITS_DIR     = os.path.join(DATA_DIR, "fits")
SPECTRA_DIR  = os.path.join(DATA_DIR, "sdss_spectra")

OUTPUT_DIR   = os.environ.get("MODELS_DIR", os.path.join(PROJECT_ROOT, "models_ouFinale"))

INDEX_PKL    = os.path.join(DATA_DIR, "index_110k.pkl")

LOG_LAM_MIN = 3.583
LOG_LAM_MAX = 3.850
N_LOG_LAM   = 2671

IMG_SIZE    = 128
N_CHANNELS  = 4

BATCH_SIZE  = 64
EPOCHS      = 500
SEED        = 42