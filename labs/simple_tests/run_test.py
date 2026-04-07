from pathlib import Path
import sys
ROOT_DIR = Path.cwd().resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.run import all_batch_emotion_label_tests

all_batch_emotion_label_tests(
    # Avoid emotions already known to be essential to model fitting
    avoid_list     = [
        "neu-joy-tru-fea-sur-dis-ang-ant",      # sad
        "neu-joy-tru-fea-sad-dis-ang-ant",      # surprise
        "neu-joy-tru-sur-sad-dis-ang-ant",      # fear
        "neu-tru-fea-sur-sad-dis-ang-ant",      # joy
        "neu-joy-tru-fea-sur-sad-dis-ang-ant"   # all
        ],
    batch_configs=[
        (128, 250,  80, 25),
        (100, 150,  60, 25),
        (75,  125,  40, 25),
        (50,  100,  20, 25),
        (32,  100,  10, 25),
        (16,  90,  8,  25),
        (4,   85,  4,  25),
        (1,   80,  4,  25),
    ],
    threaded_status = False,
)
