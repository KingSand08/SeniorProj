import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.testing import OptunaStats, LabResult

OPTUNA_DB_DIR = Path(__file__).resolve().parent / "stats" / "old"
class_test_stats = OptunaStats(
    lab_dir = OPTUNA_DB_DIR , 
    studies = [
        LabResult("optuna_emotion_n1_neu-joy-tru-fea-sur-sad-dis-ang", 
                  "optuna_emotion_cnn_neu-joy-tru-fea-sur-sad-dis-ang", 
                  "Emotion Normalization (Ant)"),
        LabResult("optuna_emotion_n1_neu-joy-tru-fea-sur-sad-dis-ant", 
                  "optuna_emotion_cnn_neu-joy-tru-fea-sur-sad-dis-ant", 
                  "Emotion Normalization (Ang)"),
        LabResult("optuna_emotion_n1_neu-joy-tru-fea-sur-sad-ang-ant", 
                  "optuna_emotion_cnn_neu-joy-tru-fea-sur-sad-ang-ant", 
                  "Emotion Normalization (Dis)"),
        LabResult("optuna_emotion_n1_neu-joy-tru-fea-sur-dis-ang-ant", 
                  "optuna_emotion_cnn_neu-joy-tru-fea-sur-dis-ang-ant", 
                  "Emotion Normalization (Sad)"),
        LabResult("optuna_emotion_n1_neu-joy-tru-fea-sad-dis-ang-ant", 
                  "optuna_emotion_cnn_neu-joy-tru-fea-sad-dis-ang-ant", 
                  "Emotion Normalization (Sur)"),
        LabResult("optuna_emotion_n1_neu-joy-tru-sur-sad-dis-ang-ant", 
                  "optuna_emotion_cnn_neu-joy-tru-sur-sad-dis-ang-ant", 
                  "Emotion Normalization (Fea)"),
        LabResult("optuna_emotion_n1_neu-joy-fea-sur-sad-dis-ang-ant", 
                  "optuna_emotion_cnn_neu-joy-fea-sur-sad-dis-ang-ant", 
                  "Emotion Normalization (Tru)"),
        LabResult("optuna_emotion_n1_neu-tru-fea-sur-sad-dis-ang-ant", 
                  "optuna_emotion_cnn_neu-tru-fea-sur-sad-dis-ang-ant", 
                  "Emotion Normalization (Joy)"),
        LabResult("optuna_emotion_n1_joy-tru-fea-sur-sad-dis-ang-ant", 
                  "optuna_emotion_cnn_joy-tru-fea-sur-sad-dis-ang-ant", 
                  "Emotion Normalization (Neu)"),
        LabResult("optuna_emotion_n1_neu-joy-tru-fea-sur-sad-dis-ang-ant", 
                  "optuna_emotion_cnn_neu-joy-tru-fea-sur-sad-dis-ang-ant", 
                  "Emotion Normalization (ALL)"),
    ]
)

class_test_stats.print_all(title="Class Test Max Scores", mode='max')