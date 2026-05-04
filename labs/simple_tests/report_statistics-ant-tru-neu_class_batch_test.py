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

def class_label_test_gen(batch_size: int, test_name:str) -> OptunaStats:
    optuna_study_name = f"n1_b{batch_size}__{test_name}"
    return OptunaStats(
        studies = [
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"Simple CNN N=1 B={batch_size} Results", SIMPLE_CNN_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"CNN N=1 B={batch_size} Results", CNN_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"FNN N=1 B={batch_size} Results", FNN_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"RNN N=1 B={batch_size} Results", RNN_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"GRU N=1 B={batch_size} Results", GRU_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"LSTM N=1 B={batch_size} Results", LSTM_LAB_PATH),
            LabResult(OPTUNA_DB_NAME, optuna_study_name, f"Attention N=1 B={batch_size} Results", ATTENTION_LAB_PATH),
            # LabResult(OPTUNA_DB_NAME, optuna_study_name, f"YamNet N=1 B={batch_size} Results", YAMNET_LAB_PATH),
        ],
    )
simple_b128_stats_ant = class_label_test_gen(128, "neu-joy-tru-fea-sur-sad-dis-ang")
simple_b75_stats_ant = class_label_test_gen(75, "neu-joy-tru-fea-sur-sad-dis-ang")
simple_b50_stats_ant = class_label_test_gen(50, "neu-joy-tru-fea-sur-sad-dis-ang")
simple_b25_stats_ant = class_label_test_gen(25, "neu-joy-tru-fea-sur-sad-dis-ang")

simple_b128_stats_tru = class_label_test_gen(128, "neu-joy-fea-sur-sad-dis-ang-ant")
simple_b75_stats_tru = class_label_test_gen(75, "neu-joy-fea-sur-sad-dis-ang-ant")
simple_b50_stats_tru = class_label_test_gen(50, "neu-joy-fea-sur-sad-dis-ang-ant")
simple_b25_stats_tru = class_label_test_gen(25, "neu-joy-fea-sur-sad-dis-ang-ant")

simple_b128_stats_neu = class_label_test_gen(128, "joy-tru-fea-sur-sad-dis-ang-ant")
simple_b75_stats_neu = class_label_test_gen(75, "joy-tru-fea-sur-sad-dis-ang-ant")
simple_b50_stats_neu = class_label_test_gen(50, "joy-tru-fea-sur-sad-dis-ang-ant")
simple_b25_stats_neu = class_label_test_gen(25, "joy-tru-fea-sur-sad-dis-ang-ant")


def print_max_res():
    print("MAX RESULTS:")
    print("NO ANTICIPATION TEST:")
    simple_b128_stats_ant.print_all(title="Simple Batch 128, Test: Ant, Results Max Scores", mode='max', cm_enabled = False)
    simple_b75_stats_ant.print_all(title="Simple Batch 75, Test: Ant, Results Max Scores", mode='max', cm_enabled = False)
    simple_b50_stats_ant.print_all(title="Simple Batch 50, Test: Ant, Results Max Scores", mode='max', cm_enabled = False)
    simple_b25_stats_ant.print_all(title="Simple Batch 25, Test: Ant, Results Max Scores", mode='max', cm_enabled = False)

    print("NO TRUST TEST:")
    simple_b128_stats_tru.print_all(title="Simple Batch 128, Test: Trust, Results Max Scores", mode='max', cm_enabled = False)
    simple_b75_stats_tru.print_all(title="Simple Batch 75, Test: Trust, Results Max Scores", mode='max', cm_enabled = False)
    simple_b50_stats_tru.print_all(title="Simple Batch 50, Test: Trust, Results Max Scores", mode='max', cm_enabled = False)
    simple_b25_stats_tru.print_all(title="Simple Batch 25, Test: Trust, Results Max Scores", mode='max', cm_enabled = False)

    print("NO NEUTRAL TEST:")
    simple_b128_stats_neu.print_all(title="Simple Batch 128, Test: Neutral, Results Max Scores", mode='max', cm_enabled = False)
    simple_b75_stats_neu.print_all(title="Simple Batch 75, Test: Neutral, Results Max Scores", mode='max', cm_enabled = False)
    simple_b50_stats_neu.print_all(title="Simple Batch 50, Test: Neutral, Results Max Scores", mode='max', cm_enabled = False)
    simple_b25_stats_neu.print_all(title="Simple Batch 25, Test: Neutral, Results Max Scores", mode='max', cm_enabled = False)
    
def print_summary_res():
    print("SUMMARY RESULTS:")
    print("NO ANTICIPATION TEST:")
    simple_b128_stats_ant.print_all(title="Simple Batch 128, Test: Ant, Results Max Scores", mode='sum', cm_enabled = False)
    simple_b75_stats_ant.print_all(title="Simple Batch 75, Test: Ant, Results Max Scores", mode='sum', cm_enabled = False)
    simple_b50_stats_ant.print_all(title="Simple Batch 50, Test: Ant, Results Max Scores", mode='sum', cm_enabled = False)
    simple_b25_stats_ant.print_all(title="Simple Batch 25, Test: Ant, Results Max Scores", mode='sum', cm_enabled = False)

    print("NO TRUST TEST:")
    simple_b128_stats_tru.print_all(title="Simple Batch 128, Test: Trust, Results Max Scores", mode='sum', cm_enabled = False)
    simple_b75_stats_tru.print_all(title="Simple Batch 75, Test: Trust, Results Max Scores", mode='sum', cm_enabled = False)
    simple_b50_stats_tru.print_all(title="Simple Batch 50, Test: Trust, Results Max Scores", mode='sum', cm_enabled = False)
    simple_b25_stats_tru.print_all(title="Simple Batch 25, Test: Trust, Results Max Scores", mode='sum', cm_enabled = False)

    print("NO NEUTRAL TEST:")
    simple_b128_stats_neu.print_all(title="Simple Batch 128, Test: Neutral, Results Max Scores", mode='sum', cm_enabled = False)
    simple_b75_stats_neu.print_all(title="Simple Batch 75, Test: Neutral, Results Max Scores", mode='sum', cm_enabled = False)
    simple_b50_stats_neu.print_all(title="Simple Batch 50, Test: Neutral, Results Max Scores", mode='sum', cm_enabled = False)
    simple_b25_stats_neu.print_all(title="Simple Batch 25, Test: Neutral, Results Max Scores", mode='sum', cm_enabled = False)
    
print_summary_res()
print_max_res()