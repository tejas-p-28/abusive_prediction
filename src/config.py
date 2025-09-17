from typing import Final


EMBEDDING_MODEL: Final[str] = "all-MiniLM-L6-v2"
EMBEDDING_BATCH: Final[int] = 64
CONTEXT_WINDOW: Final[int] = 6 # last N turns to consider for escalation
CRISIS_THRESHOLD: Final[float] = 0.75
ESCLATION_SCORE_THRESHOLD: Final[float] = 0.6
MODEL_DIR: Final[str] = "models"