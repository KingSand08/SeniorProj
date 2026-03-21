import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.pytorch.testing import OptunaStats, LabResult

OPTUNA_DB_DIR = Path(__file__).resolve().parent / "stats"

lstm_stats = OptunaStats(
    OPTUNA_DB_DIR,
    [
        LabResult("optuna_emotion_n1", "optuna_emotion_lstm", "Emotion Normalization"),
    ],
)

lstm_stats.print_all(title="LSTM Max Scores", max=True)
