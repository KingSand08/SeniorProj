from pathlib import Path
import sys
ROOT_DIR = Path.cwd().resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.run import all_batch_emotion_label_tests

all_batch_emotion_label_tests(
    # Avoid emotions already known to be essential to model fitting
    avoid_list     = [
        "neu-joy-tru-fea-sur-sad-dis-ant",      # anger
        "neu-joy-tru-fea-sur-sad-ang-ant",      # disgust
        "neu-joy-tru-fea-sur-dis-ang-ant",      # sad
        "neu-joy-tru-fea-sad-dis-ang-ant",      # surprise
        "neu-joy-tru-sur-sad-dis-ang-ant",      # fear
        "neu-tru-fea-sur-sad-dis-ang-ant",      # joy
        "neu-joy-tru-fea-sur-sad-dis-ang-ant"   # all
        ],
    batch_configs=[
        (128, 250,  80, 5),
        (75,  125,  40, 5),
        (50,  100,  20, 5),
        (25,  90,   8,  5),
        (1,   80,   4,  5),
    ],
    threaded_status = False,
)
