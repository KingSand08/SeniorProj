from pathlib import Path
import sys
ROOT_DIR = Path.cwd().resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.run import batch_test



batch_test(
    type='e',
    
    epoch_n = 80, patience_n = 4, trial_n = 20, n_batch_size = 1, 
    # db_path = ROOT_DIR / "datasets" / "categories" / "emotion_combinations" / "norm" / "data_n_1_neu-joy-tru-fea-sur-sad-dis-ang.xlsx",
    db_path = ROOT_DIR / "datasets" / "categories" / "data_n_1.xlsx",
    db_name = "optuna_emotion_simple",
    threaded_status = False,
)
