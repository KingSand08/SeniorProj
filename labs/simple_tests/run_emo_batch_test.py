from pathlib import Path
import sys
ROOT_DIR = Path.cwd().resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.run import all_batch_tests

all_batch_tests(
    type='e',
    
    # n_batch_size, epoch_n, patience_n, trial_n
    # Avoid emotions already known to be essential to model fitting
    batch_configs = [
        (128, 250,  80, 20),
        (75,  125,  40, 20),
        (50,  100,  20, 20),
        (25,  90,   8,  20),
        (1,   80,   4,  20),
    ],
    
    # db_path = ROOT_DIR / "datasets" / "categories" / "emotion_combinations" / "norm" / "data_n_1_neu-joy-tru-fea-sur-sad-dis-ang.xlsx",
    db_path = ROOT_DIR / "datasets" / "categories" / "data_n_1.xlsx",
    db_name = "optuna_emotion_simple",
    threaded_status = False,
)
