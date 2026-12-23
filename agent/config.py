import os
from datetime import timedelta, timezone
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
NOTES_DIR = PROJECT_DIR / "notes"
DEADLINES_FILE = PROJECT_DIR / "data" / "deadlines.json"

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-4B")
MAX_NEW_TOKENS = 512

MAX_STEPS = 6

LOCAL_TIMEZONE = timezone(timedelta(hours=4))
