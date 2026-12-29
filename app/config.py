import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_PATH = BASE_DIR / "frontend" / "index.html"
DATA_DIR = BASE_DIR / "data"

DEFAULT_DIM = int(os.getenv("VECTORDB_DIM", "64"))
DEFAULT_M = int(os.getenv("VECTORDB_M", "16"))
DEFAULT_EF_CONSTRUCTION = int(os.getenv("VECTORDB_EF_CONSTRUCTION", "64"))
DEFAULT_EF_SEARCH = int(os.getenv("VECTORDB_EF_SEARCH", "48"))
