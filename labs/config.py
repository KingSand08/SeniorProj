"""This module is for containing all of the project constants"""
import os

EMOTION_LABELS = ["Neutral", "Joy", "Trust", "Fear", "Surprise", "Sadness", "Disgust", "Anger", "Anticipation"]
INTENSITY_LABELS = ["INeutral", "I1", "I2", "I3"]
AUDIO_FILE_PATH = os.path.abspath(os.path.join(os.getcwd(), os.pardir, "datasets", "files")) 
DATA_PATH = os.path.abspath(os.path.join(os.getcwd(), os.pardir, "datasets", "categories", "data.xlsx"))
CACHE_DIR = "./cache/waveform_cache/emotion"
SAMPLE_RATE = 16000
LONGEST_VIDEO = 4 # In seconds
NUM_SAMPLES = SAMPLE_RATE * LONGEST_VIDEO

PROFILE_LOGDIR = "./logs/"
EMOTION_CLASSES = 9
INTENSITY_CLASSES = 3
BATCH_SIZE = 128

TEST_EPOCH = 1
TEST_EPOCHS = 10
EPOCHS = 100
MAX_EPOCHS = 200

OPTIMIZE_EPOCHES = 100