from pathlib import Path
import sys
ROOT_DIR = Path.cwd().resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.run import all_batch_tests

all_batch_tests(
    # Avoid emotions already known to be essential to model fitting
    batch_configs = [
        (128, 250,  80, 10),
        (75,  125,  40, 10),
        (50,  100,  20, 10),
        (25,  90,   8,  10),
        (1,   80,   4,  10),
    ],
    # db_path = ROOT_DIR / "datasets" / "categories" / "emotion_combinations" / "norm" / "data_n_1_neu-joy-tru-fea-sur-sad-dis-ang.xlsx",
    db_path = ROOT_DIR / "datasets" / "categories" / "data_n_1.xlsx",
    db_name = "optina_emotion_simple",
    threaded_status = False,
)
