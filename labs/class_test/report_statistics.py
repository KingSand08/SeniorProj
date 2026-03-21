import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.pytorch.testing import OptunaStats, LabResult

# OPTUNA_DB_DIR_OLD = Path(__file__).resolve().parent / "stats" / "n1"
# class_test_stats = OptunaStats(OPTUNA_DB_DIR_OLD , [
#     LabResult(db_name="optuna_emotion_n1_neu-joy-tru-fea-sur-sad-dis-ang", 
#               study_name="optuna_emotion_cnn_neu-joy-tru-fea-sur-sad-dis-ang", 
#               print_name="Emotion Normalization (Ant)"),
#     LabResult(db_name="optuna_emotion_n1_neu-joy-tru-fea-sur-sad-dis-ant", 
#               study_name="optuna_emotion_cnn_neu-joy-tru-fea-sur-sad-dis-ant", 
#               print_name="Emotion Normalization (Ang)"),
#     LabResult(db_name="optuna_emotion_n1_neu-joy-tru-fea-sur-sad-ang-ant", 
#               study_name="optuna_emotion_cnn_neu-joy-tru-fea-sur-sad-ang-ant", 
#               print_name="Emotion Normalization (Dis)"),
#     LabResult(db_name="optuna_emotion_n1_neu-joy-tru-fea-sur-dis-ang-ant", 
#               study_name="optuna_emotion_cnn_neu-joy-tru-fea-sur-dis-ang-ant", 
#               print_name="Emotion Normalization (Sad)"),
#     LabResult(db_name="optuna_emotion_n1_neu-joy-tru-fea-sad-dis-ang-ant", 
#               study_name="optuna_emotion_cnn_neu-joy-tru-fea-sad-dis-ang-ant", 
#               print_name="Emotion Normalization (Sur)"),
#     LabResult(db_name="optuna_emotion_n1_neu-joy-tru-sur-sad-dis-ang-ant", 
#               study_name="optuna_emotion_cnn_neu-joy-tru-sur-sad-dis-ang-ant", 
#               print_name="Emotion Normalization (Fea)"),
#     LabResult(db_name="optuna_emotion_n1_neu-joy-fea-sur-sad-dis-ang-ant", 
#               study_name="optuna_emotion_cnn_neu-joy-fea-sur-sad-dis-ang-ant", 
#               print_name="Emotion Normalization (Tru)"),
#     LabResult(db_name="optuna_emotion_n1_neu-tru-fea-sur-sad-dis-ang-ant", 
#               study_name="optuna_emotion_cnn_neu-tru-fea-sur-sad-dis-ang-ant", 
#               print_name="Emotion Normalization (Joy)"),
#     LabResult(db_name="optuna_emotion_n1_joy-tru-fea-sur-sad-dis-ang-ant", 
#               study_name="optuna_emotion_cnn_joy-tru-fea-sur-sad-dis-ang-ant", 
#               print_name="Emotion Normalization (Neu)"),
#     LabResult(db_name="optuna_emotion_n1_neu-joy-tru-fea-sur-sad-dis-ang-ant", 
#               study_name="optuna_emotion_cnn_neu-joy-tru-fea-sur-sad-dis-ang-ant", 
#               print_name="Emotion Normalization (ALL)"),
# ])

OPTUNA_DB_DIR = Path(__file__).resolve().parent / "stats"
class_test_stats = OptunaStats(OPTUNA_DB_DIR , [
    # LabResult(db_name="optuna_emotion_n1_neu-joy-tru-fea-sur-sad-dis-ang", 
    #           study_name="optuna_emotion_cnn_neu-joy-tru-fea-sur-sad-dis-ang", 
    #           print_name="Emotion Normalization (Ant)"),
    # LabResult(db_name="optuna_emotion_n1_neu-joy-tru-fea-sur-sad-dis-ant", 
    #           study_name="optuna_emotion_cnn_neu-joy-tru-fea-sur-sad-dis-ant", 
    #           print_name="Emotion Normalization (Ang)"),
    # LabResult(db_name="optuna_emotion_n1_neu-joy-tru-fea-sur-sad-ang-ant", 
    #           study_name="optuna_emotion_cnn_neu-joy-tru-fea-sur-sad-ang-ant", 
    #           print_name="Emotion Normalization (Dis)"),
    # LabResult(db_name="optuna_emotion_n1_neu-joy-tru-fea-sur-dis-ang-ant", 
    #           study_name="optuna_emotion_cnn_neu-joy-tru-fea-sur-dis-ang-ant", 
    #           print_name="Emotion Normalization (Sad)"),
    # LabResult(db_name="optuna_emotion_n1_neu-joy-tru-fea-sad-dis-ang-ant", 
    #           study_name="optuna_emotion_cnn_neu-joy-tru-fea-sad-dis-ang-ant", 
    #           print_name="Emotion Normalization (Sur)"),
    # LabResult(db_name="optuna_emotion_n1_neu-joy-tru-sur-sad-dis-ang-ant", 
    #           study_name="optuna_emotion_cnn_neu-joy-tru-sur-sad-dis-ang-ant", 
    #           print_name="Emotion Normalization (Fea)"),
    # LabResult(db_name="optuna_emotion_n1_neu-joy-fea-sur-sad-dis-ang-ant", 
    #           study_name="optuna_emotion_cnn_neu-joy-fea-sur-sad-dis-ang-ant", 
    #           print_name="Emotion Normalization (Tru)"),
    # LabResult(db_name="optuna_emotion_n1_neu-tru-fea-sur-sad-dis-ang-ant", 
    #           study_name="optuna_emotion_cnn_neu-tru-fea-sur-sad-dis-ang-ant", 
    #           print_name="Emotion Normalization (Joy)"),
    # LabResult(db_name="optuna_emotion_n1_joy-tru-fea-sur-sad-dis-ang-ant", 
    #           study_name="optuna_emotion_cnn_joy-tru-fea-sur-sad-dis-ang-ant", 
    #           print_name="Emotion Normalization (Neu)"),
    LabResult(db_name="optuna_emotion_n1_neu-joy-tru-fea-sur-sad-dis-ang-ant", 
              study_name="optuna_emotion_cnn_neu-joy-tru-fea-sur-sad-dis-ang-ant", 
              print_name="Emotion Normalization (ALL)"),
])

class_test_stats.print_all(title="Class Test Max Scores", max=True)