import sys
from pathlib import Path

LABS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LABS_DIR))

from lab_reviews import OptunaStats, LabResult

OPTUNA_DB_DIR = Path(__file__).resolve().parent / "stats" 
cnn_stats = OptunaStats(OPTUNA_DB_DIR , [
    LabResult("emotion_n1", "optuna_emotion_rnn", "Emotion Normalization"),
    LabResult("emotion_n2", "optuna_emotion_rnn", "Emotion Partition Normalization"),
    LabResult("emotion_n3", "optuna_emotion_rnn", "Emotion Insured Equal Partition Normalization"),
])

cnn_stats.print_all(title="All RNN Test Scores")
cnn_stats.print_all(title="RNN Max Scores", max=True)