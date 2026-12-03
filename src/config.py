# Configuracion de mis variables utilizadas
import os
from pathlib import Path

# General
SEED = 42

# API
API = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
COLUMNS = [
    "unique_key",
    "created_date",
    "closed_date",
    "complaint_type",
    "borough",
    "open_data_channel_type",
    "location_type",
]
# Periodo de consulta: inicio incluido, fin excluido
START_DATE = os.getenv("NYC311_START_DATE", "2025-01-01")
END_DATE = os.getenv("NYC311_END_DATE", "2025-02-01")
MAX_ROWS = 300000

QUERY = {
    "$select": ",".join(COLUMNS),
    "$where": (
        f"created_date >= '{START_DATE}T00:00:00' AND "
        f"created_date < '{END_DATE}T00:00:00' AND unique_key like '%0'"
    ),
    "$order": "created_date ASC, unique_key ASC",
}

CACHE = (
    Path(__file__).resolve().parent / "data" / f"nyc311_{START_DATE}_{END_DATE}.json"
)

RESULTS_DIR = Path("results") / f"{START_DATE}_{END_DATE}"

# VARIABLES
CAT_FEATURES = [
    "complaint_type",
    "borough",
    "open_data_channel_type",
    "location_type",
    "weekday",
]
NUM_FEATURES = ["hour"]
TARGET = "P_24h"

# SPLIT
TEST_SIZE = 0.2

## MLFLOW (Model Versioning)
MLFLOW_TRACKING_URL = "mlruns/"
# MLFLOW_TRACKING_URL = "http://mlflow.vanotole-lab.com"
MLFLOW_EXPERIMENT_NAME = "housing_ml"
