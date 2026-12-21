"""AquaShift AI configuration. Override with environment variables."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "AquaShift_AI_Master_Dataset.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

HOST = os.environ.get("AQUASHIFT_HOST", "127.0.0.1")
PORT = int(os.environ.get("AQUASHIFT_PORT", "5000"))
# Debug is OFF by default and must never be enabled while the tunnel is public.
DEBUG = os.environ.get("AQUASHIFT_DEBUG", "0") == "1"

RANDOM_STATE = 42
TEST_SIZE = 0.2
HOURS_PER_YEAR = 8760

SIMULATED_NOTICE = ("All metrics are measured on SIMULATED data (data_origin = Simulated_Engineering). "
                    "They describe how well a model recovers the simulator's relationships, "
                    "not real-world generalisation.")
