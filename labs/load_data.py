import os
import time
from datetime import timedelta

import torch as pt
import torchaudio as ta
from torchsummary import summary
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import numpy as np

from tqdm.notebook import tqdm
import sys
from pathlib import Path

# IMPORT TONEAI
root_dir = Path.cwd().resolve().parent.parent
sys.path.insert(0, str(root_dir))
from toneai_config import FRAMEWORK_PATH, AUDIO_FILE_PATH, DATASET_PATH, CACHE_DIR, SAMPLE_RATE, NUM_SAMPLES, EMOTION_LABELS, INTENSITY_LABELS 

sys.path.insert(0, str(FRAMEWORK_PATH))
from preprocessing.pytorch.toneai_dataset import ToneAudioWaveDataset
from preprocessing.pytorch.toneai_metrics import ToneAIMetrics

from labs.lab_reviews import print_split_class_counts

if pt.cuda.is_available():
    device='cuda'
elif pt.backends.mps.is_available():
    device = pt.device("mps")
else:
    device='cpu'
print("Device:", device)

generator = pt.Generator().manual_seed(42)

emotion_metrics = ToneAIMetrics(len(EMOTION_LABELS), device, dataset_name='Emotion Dataset')
intensity_metrics = ToneAIMetrics(len(INTENSITY_LABELS), device, dataset_name='Intensity Dataset')

melspectogram=ta.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=1024,
    hop_length=512,
    n_mels=64
)

loss_fn=pt.nn.CrossEntropyLoss()

ds_emotion = ToneAudioWaveDataset(
    dataset_file=DATASET_PATH  / globals().get("DATASET_USED"),
    audio_dirs_path=AUDIO_FILE_PATH,
    transformation=melspectogram,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    device=device,
    dataset_type="emotion",
    use_cache=True,        # Runtime caching enabled after this if changed to true
    save_to_disk=True,
    cache_dir=CACHE_DIR,   # Disk caching enabled if this is uncommented
)

emotion_train_loader = DataLoader(
    ds_emotion,
    shuffle=False,
    pin_memory = (device == "cuda")
)

start_time = time.time()
for data in tqdm(emotion_train_loader, desc=f"[Uncached][Emotion Model] Loading Data... ", leave=False):
    pass
end_time = time.time()
duration = timedelta(seconds=end_time - start_time)
print(f"[{str(duration).split('.')[0]}][{len(emotion_train_loader.dataset.cached_data)}/{len(ds_emotion)}][Emotion Model] Finished, cache preprocessing. Now ready to test the cache...")

emotion_train_loader.dataset.set_save_to_disk(save_to_disk=False) # USE RAM CACHE METHOD

# audio_labels is a pandas DataFrame of one-hot rows
targets = ds_emotion.audio_labels.to_numpy().argmax(axis=1)

SEED = 1234
all_idx = np.arange(len(targets))

# 1) Train (80%) vs Temp (20%), stratified
train_idx, temp_idx = train_test_split(
    all_idx,
    test_size=0.2,
    shuffle=True,
    stratify=targets,
    random_state=SEED,
)

# 2) Temp (20%) -> Val (10%) + Test (10%), stratified
temp_targets = targets[temp_idx]
val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.5,
    shuffle=True,
    stratify=temp_targets,
    random_state=SEED,
)

# Wrap as subsets (so len(...) reflects the split)
ds_emotion_train = Subset(ds_emotion, train_idx)
ds_emotion_val   = Subset(ds_emotion, val_idx)
ds_emotion_test  = Subset(ds_emotion, test_idx)

# DataLoaders
emotion_train_dataloader = DataLoader(
    ds_emotion_train,
    pin_memory=(device == "cuda"),
    shuffle=True,
)

emotion_val_dataloader = DataLoader(
    ds_emotion_val,
    pin_memory=(device == "cuda"),
    shuffle=False,
)

emotion_test_dataloader = DataLoader(
    ds_emotion_test,
    pin_memory=(device == "cuda"),
    shuffle=False,
)

print_split_class_counts(ds_emotion, ds_emotion_train, EMOTION_LABELS, "TRAIN")
print('\n')
print_split_class_counts(ds_emotion, ds_emotion_val, EMOTION_LABELS, "VAL")
print('\n')
print_split_class_counts(ds_emotion, ds_emotion_test, EMOTION_LABELS, "TEST")

# Test Training Set
start_time = time.time()

n = len(ds_emotion)
n_train = len(emotion_train_dataloader.dataset)
n_val = len(emotion_val_dataloader.dataset)
n_test = len(emotion_test_dataloader.dataset)

for data in tqdm(emotion_train_dataloader, desc=f"[Cached][Emotion Model][TRAINING SET] Loading Data... ", leave=False):
    pass
end_time = time.time()
duration = timedelta(seconds=end_time - start_time)
print(f"[{str(duration).split('.')[0]}][Cached][{len(emotion_train_dataloader.dataset)}|{(n_train/n)*100:.2f}%][Emotion Model][TRAINING SET] Finished loading! Dataset ready for validation set...")

# Test Validation Set
start_time = time.time()
for data in tqdm(emotion_val_dataloader, desc=f"[Cached][Emotion Model][VALIDATION SET] Loading Data... ", leave=False):
    pass
end_time = time.time()
duration = timedelta(seconds=end_time - start_time)
print(f"[{str(duration).split('.')[0]}][Cached][{len(emotion_val_dataloader.dataset)}|{(n_val/n)*100:.2f}%][Emotion Model][VALIDATION SET] Finished loading! Dataset ready for test set...")

# Test Test Set
start_time = time.time()
for data in tqdm(emotion_test_dataloader, desc=f"[Cached][Emotion Model][TEST SET] Loading Data... ", leave=False):
    pass
end_time = time.time()
duration = timedelta(seconds=end_time - start_time)
print(f"[{str(duration).split('.')[0]}][Cached][{n_test}|{(n_test/n)*100:.2f}%][Emotion Model][TEST SET] Finished loading all sets! Dataset ready for model training!")

