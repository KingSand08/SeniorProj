import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.pytorch.testing import OptunaStats, LabResult

OPTUNA_DB_DIR = Path(__file__).resolve().parent / "stats" 
cnn_stats = OptunaStats(OPTUNA_DB_DIR , [
    LabResult("optuna_emotion_n1", "optuna_emotion_cnn", "Emotion Normalization"),
    LabResult("optuna_emotion_n2", "optuna_emotion_cnn", "Emotion Partition Normalization"),
    LabResult("optuna_emotion_n3", "optuna_emotion_cnn", "Emotion Insured Equal Partition Normalization"),
    LabResult("optuna_emotion", "optuna_emotion_n1_ant", "True Emotion Test Results")
])

# cnn_stats.print_all(title="All CNN Test Scores")
cnn_stats.print_all(title="CNN Max Scores", max=True)
