import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.testing import OptunaStats, LabResult

OPTUNA_DB_DIR = Path(__file__).resolve().parent / "stats"

class_test_stats = OptunaStats(
    OPTUNA_DB_DIR,
    [
        LabResult("optuna_emotion_n1", "optuna_emotion_class_test", "Emotion Normalization"),
    ],
)

class_test_stats.print_all(title="Class Test Max Scores", max=True)
