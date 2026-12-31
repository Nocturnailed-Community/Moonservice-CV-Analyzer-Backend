import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # variabel environment asli tetap diutamakan


def env(name: str, default: str = "") -> str:
    return os.getenv(name) or default


DATA_DIR = Path(env("DATA_DIR", str(ROOT / "data")))
MODEL_DIR = DATA_DIR / "models"
FEATURES_FILE = DATA_DIR / "features.yaml"
API_KEY = env("API_KEY")
EMBED_MODEL = env("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
EMBED_PREFIX = os.getenv("EMBED_PREFIX", "")
EMBED_DEVICE = env("EMBED_DEVICE", "cpu")
LLM_API_KEY = env("LLM_API_KEY")
LLM_BASE_URL = env("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = env("LLM_MODEL", "gpt-4o-mini")
DEFAULT_MODEL = env("DEFAULT_MODEL", "similarity")
HEADER_THRESHOLD = float(env("HEADER_THRESHOLD", "0.75"))
LINE_THRESHOLD = float(env("LINE_THRESHOLD", "0.55"))
QDRANT_URL = env("QDRANT_URL")
MASK_LLM = env("MASK_LLM", "true").lower() == "true"
MASK_VECTOR = env("MASK_VECTOR", "false").lower() == "true"
TEMPLATE_THRESHOLD = float(env("TEMPLATE_THRESHOLD", "0.6"))
AUTO_TRAIN_EVERY = int(env("AUTO_TRAIN_EVERY", "0"))
AUTO_TRAIN_ALGORITHM = env("AUTO_TRAIN_ALGORITHM", "logreg")
MAX_UPLOAD_BYTES = int(env("MAX_UPLOAD_MB", "5")) * 1024 * 1024


def init_dirs() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not FEATURES_FILE.exists():
        FEATURES_FILE.write_text((ROOT / "features.yaml").read_text(encoding="utf-8"), encoding="utf-8")
