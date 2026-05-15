"""This module is for containing all of the project constants"""
from pathlib import Path
import random
import numpy as np
import torch as pt


EMOTION_LABELS = ["Neutral", "Joy", "Trust", "Fear", "Surprise", "Sadness", "Disgust", "Anger", "Anticipation"]
INTENSITY_LABELS = ["INeutral", "I1", "I2", "I3"]

MIN_EMOTIONS = 4
CODES = {e: e[:3].lower() for e in EMOTION_LABELS}

MIN_INTENSITIES = 3
I_CODES = {i: i[:3].lower() for i in INTENSITY_LABELS}

DATASET_PARTITION = {
    "voice": ["CREMA-D", "JL Corpus", "MELD", "RAVDESS", "SAVEE", "TESS"],
    "noise": ["EmoGator", "VIVAE"]
}

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "datasets"
LAB_PATH = ROOT_DIR / "labs"
FRAMEWORK_PATH = ROOT_DIR / "preprocessing" / "pytorch"
TENSORFLOW_FRAMEWORK_PATH = ROOT_DIR / "preprocessing" / "tensorflow"


AUDIO_FILE_PATH = DATA_PATH / "files"
DATASET_PATH = DATA_PATH / "categories"
FULL_DATA_PATH = DATA_PATH / "categories" / "data.xlsx"
EMOTION_CACHE_DIR = LAB_PATH / "cache"/ "waveform_cache" / "emotion"
INTENSITY_CACHE_DIR = LAB_PATH / "cache"/ "waveform_cache" / "intensity"
MODELS_DIR = ROOT_DIR / "models"

SAMPLE_RATE = 16000
LONGEST_VIDEO = 4 # In seconds
NUM_SAMPLES = SAMPLE_RATE * LONGEST_VIDEO

PROFILE_LOGDIR = "./logs/"
EMOTION_CLASSES = 9
INTENSITY_CLASSES = 3
BATCH_SIZE=128

TEST_EPOCH=1
TEST_EPOCHS=10
EPOCHS=100
MAX_EPOCHS=200

OPTIMIZE_EPOCHES = 100

SEED = 42
def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    pt.manual_seed(SEED)
    pt.cuda.manual_seed_all(SEED)
    pt.backends.cudnn.deterministic = True
    pt.backends.cudnn.benchmark = False


# Reports
OPTUNA_EMOTION_DB_NAME = "optuna_emotion_simple"
OPTUNA_INTENSITY_DB_NAME = "optuna_intensity_simple"

SIMPLE_CNN_LAB_PATH = ROOT_DIR / "labs" / "SimpleCNN" / "stats"
CNN_LAB_PATH = ROOT_DIR / "labs" / "CNN" / "stats"
FNN_LAB_PATH = ROOT_DIR / "labs" / "FNN" / "stats"
RNN_LAB_PATH = ROOT_DIR / "labs" / "RNN" / "stats"
GRU_LAB_PATH = ROOT_DIR / "labs" / "GRU" / "stats"
LSTM_LAB_PATH = ROOT_DIR / "labs" / "LSTM" / "stats"
ATTENTION_LAB_PATH = ROOT_DIR / "labs" / "Attention" / "stats"
YAMNET_LAB_PATH = ROOT_DIR / "labs" / "YamNet" / "stats""""This module is for containing all of the project constants"""
from pathlib import Path
import random
import numpy as np
import torch as pt


EMOTION_LABELS = ["Neutral", "Joy", "Trust", "Fear", "Surprise", "Sadness", "Disgust", "Anger", "Anticipation"]
INTENSITY_LABELS = ["INeutral", "I1", "I2", "I3"]

MIN_EMOTIONS = 4
CODES = {e: e[:3].lower() for e in EMOTION_LABELS}

MIN_INTENSITIES = 3
I_CODES = {i: i[:3].lower() for i in INTENSITY_LABELS}

DATASET_PARTITION = {
    "voice": ["CREMA-D", "JL Corpus", "MELD", "RAVDESS", "SAVEE", "TESS"],
    "noise": ["EmoGator", "VIVAE"]
}

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "datasets"
LAB_PATH = ROOT_DIR / "labs"
FRAMEWORK_PATH = ROOT_DIR / "preprocessing" / "pytorch"
TENSORFLOW_FRAMEWORK_PATH = ROOT_DIR / "preprocessing" / "tensorflow"


AUDIO_FILE_PATH = DATA_PATH / "files"
DATASET_PATH = DATA_PATH / "categories"
FULL_DATA_PATH = DATA_PATH / "categories" / "data.xlsx"
EMOTION_CACHE_DIR = LAB_PATH / "cache"/ "waveform_cache" / "emotion"
INTENSITY_CACHE_DIR = LAB_PATH / "cache"/ "waveform_cache" / "intensity"
MODELS_DIR = ROOT_DIR / "models"

SAMPLE_RATE = 16000
LONGEST_VIDEO = 4 # In seconds
NUM_SAMPLES = SAMPLE_RATE * LONGEST_VIDEO

PROFILE_LOGDIR = "./logs/"
EMOTION_CLASSES = 9
INTENSITY_CLASSES = 3
BATCH_SIZE=128

TEST_EPOCH=1
TEST_EPOCHS=10
EPOCHS=100
MAX_EPOCHS=200

OPTIMIZE_EPOCHES = 100

SEED = 42
def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    pt.manual_seed(SEED)
    pt.cuda.manual_seed_all(SEED)
    pt.backends.cudnn.deterministic = True
    pt.backends.cudnn.benchmark = False


# Reports
OPTUNA_EMOTION_DB_NAME = "optuna_emotion_simple"
OPTUNA_INTENSITY_DB_NAME = "optuna_intensity_simple"

SIMPLE_CNN_LAB_PATH = ROOT_DIR / "labs" / "SimpleCNN" / "stats"
CNN_LAB_PATH = ROOT_DIR / "labs" / "CNN" / "stats"
FNN_LAB_PATH = ROOT_DIR / "labs" / "FNN" / "stats"
RNN_LAB_PATH = ROOT_DIR / "labs" / "RNN" / "stats"
GRU_LAB_PATH = ROOT_DIR / "labs" / "GRU" / "stats"
LSTM_LAB_PATH = ROOT_DIR / "labs" / "LSTM" / "stats"
ATTENTION_LAB_PATH = ROOT_DIR / "labs" / "Attention" / "stats"
YAMNET_LAB_PATH = ROOT_DIR / "labs" / "YamNet" / "stats"

# DEMO
EMOTION_MODEL_USED = MODELS_DIR / "emo-cnnnetwork-b50-no_neutral.pt"
INTENSITY_MODEL_USED = MODELS_DIR / "inten-lstmmodel-b1.pt"

SECS_CAPTURED = 2