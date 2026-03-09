import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.pytorch.testing import OptunaStats, LabResult

OPTUNA_DB_DIR = Path(__file__).resolve().parent / "stats" 
cnn_stats = OptunaStats(OPTUNA_DB_DIR , [
    LabResult("optuna_emotion_n1", "optuna_emotion_rnn", "Emotion Normalization (ALL)"),
    LabResult("optuna_emotion_n1", "optuna_emotion_rnn_ant", "Emotion Normalization (Ant)"),
])

# cnn_stats.print_all(title="All RNN Test Scores")
cnn_stats.print_all(title="RNN Max Scores", max=True)
