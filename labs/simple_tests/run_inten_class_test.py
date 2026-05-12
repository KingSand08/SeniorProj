from pathlib import Path
import sys
ROOT_DIR = Path.cwd().resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.run import all_batch_intensity_label_tests

all_batch_intensity_label_tests(
    test_type='i',
    
    avoid_list     = [
        "ine-i1-i2-i3"   # all
        ],
    
    # n_batch_size, epoch_n, patience_n, trial_n
    batch_configs=[
        (128, 250,  80, 15),
        (75,  125,  40, 15),
        (50,  100,  20, 15),
        (25,  90,   8,  15),
    ],
    threaded_status = False,
)
