import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.testing import OptunaStats, LabResult

# Optuna DB Name
OPTUNA_DB_NAME = "optuna_emotion_simple"

# Lab Paths
SIMPLE_CNN_LAB_PATH = ROOT_DIR / "labs" / "SimpleCNN" / "stats"
CNN_LAB_PATH = ROOT_DIR / "labs" / "CNN" / "stats"
FNN_LAB_PATH = ROOT_DIR / "labs" / "FNN" / "stats"
RNN_LAB_PATH = ROOT_DIR / "labs" / "RNN" / "stats"
GRU_LAB_PATH = ROOT_DIR / "labs" / "GRU" / "stats"
LSTM_LAB_PATH = ROOT_DIR / "labs" / "LSTM" / "stats"
ATTENTION_LAB_PATH = ROOT_DIR / "labs" / "Attention" / "stats"
YAMNET_LAB_PATH = ROOT_DIR / "labs" / "YamNet" / "stats"

def class_test_gen(batch_size: int) -> OptunaStats:
    optuna_study_name = f"n1_b{batch_size}"
    return OptunaStats(
        studies = [
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"Simple CNN N=1 B={batch_size} Results", CNN_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"CNN N=1 B={batch_size} Results", CNN_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"FNN N=1 B={batch_size} Results", FNN_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"RNN N=1 B={batch_size} Results", RNN_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"GRU N=1 B={batch_size} Results", GRU_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"LSTM N=1 B={batch_size} Results", LSTM_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"Attention N=1 B={batch_size} Results", ATTENTION_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"YamNet N=1 B={batch_size} Results", YAMNET_LAB_PATH),
        ],
    )
simple_b128_stats = class_test_gen(128)
simple_b75_stats = class_test_gen(75)
simple_b50_stats = class_test_gen(50)
simple_b25_stats = class_test_gen(25)
simple_b1_stats = class_test_gen(1)

simple_b128_stats.print_all(title="Simple Batch 128 Results Max Scores", mode='max', cm_enabled = False)
simple_b75_stats.print_all(title="Simple Batch 75 Results Max Scores", mode='max', cm_enabled = False)
simple_b50_stats.print_all(title="Simple Batch 50 Results Max Scores", mode='max', cm_enabled = False)
simple_b25_stats.print_all(title="Simple Batch 25 Results Max Scores", mode='max', cm_enabled = False)
simple_b1_stats.print_all(title="Simple Batch 1 Results Max Scores", mode='max', cm_enabled = False)

simple_b128_stats.print_all(title="Simple Batch 128 Results Trial Evals", mode='sum')
simple_b75_stats.print_all(title="Simple Batch 75 Results Trial Evals", mode='sum')
simple_b50_stats.print_all(title="Simple Batch 50 Results Trial Evals", mode='sum')
simple_b25_stats.print_all(title="Simple Batch 25 Results Trial Evals", mode='sum')
simple_b1_stats.print_all(title="Simple Batch 1 Results Trial Evals", mode='sum')
