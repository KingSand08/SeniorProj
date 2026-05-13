import os
from pathlib import Path
import sys
import time
from datetime import timedelta
from typing import Literal

from tqdm.auto import tqdm
import torch as pt
import torchaudio as ta
from torchsummary import summary
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import numpy as np

from toneai.ml.dataset import ToneAudioWaveDataset
from toneai.ml.metrics import ToneAIMetrics, print_split_class_counts
from toneai_config import AUDIO_FILE_PATH, EMOTION_CACHE_DIR, INTENSITY_CACHE_DIR, SAMPLE_RATE, NUM_SAMPLES, EMOTION_LABELS, INTENSITY_LABELS, SEED, seed_everything



class ToneAIDataManger():
    """Class for holding the preprocessing information.
    Args:
        - dataset_used Path
        - ds_emotion (ToneAudioWaveDataset)
        - ds_emotion_train (torch.Subset)
        - ds_emotion_val (torch.Subset)
        - ds_emotion_test (torch.Subset)
        - train_dataloader (torch.DataLoader)
        - val_dataloader (torch.DataLoader)
        - test_dataloader (torch.DataLoader)
        - toneai_metrics (ToneAIMetrics): Metric container and manager.
        - loss_fn (torch.nn.CrossEntropyLoss): Default value of pt.nn.CrossEntropyLoss().
        - device (torch.device): Default value of 'cpu'.
    
    """
    
    def __init__(self, dataset_used: Path, ds_emotion: ToneAudioWaveDataset, ds_emotion_train: Subset, ds_emotion_val: Subset, ds_emotion_test: Subset, train_dataloader: DataLoader, val_dataloader: DataLoader, test_dataloader: DataLoader, toneai_metrics: ToneAIMetrics, batch_size: int, loss_fn: pt.nn.CrossEntropyLoss = pt.nn.CrossEntropyLoss(), device: pt.device = 'cpu'):
        self.dataset_used = dataset_used
        self.ds_emotion = ds_emotion
        self.ds_emotion_train = ds_emotion_train
        self.ds_emotion_val = ds_emotion_val
        self.ds_emotion_test = ds_emotion_test
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader
        self.metrics = toneai_metrics
        self.batch_size = batch_size
        self.loss_fn = loss_fn
        self.device = device



def load_data(type: Literal['emotion', 'emo', 'e', 'intensity', 'inten' , 'i', 'both', 'b'], dataset_used, enable_threads:bool, emo_labels = None, inten_labels = None, batch_size: int = 1) -> ToneAIDataManger:
    """Loads the preprossing with options for different emotion model labels and intensity model labels."""
    if enable_threads:
        N = min(8, os.cpu_count() // 2)
        os.environ["OMP_NUM_THREADS"] = str(N)
        pt.set_num_threads(N)
    
    if pt.cuda.is_available():
        device='cuda'
    elif pt.backends.mps.is_available():
        device = pt.device("mps")
    else:
        device='cpu'
    print("Device:", device)

    seed_everything()
    _g = pt.Generator().manual_seed(SEED)
    
    melspectogram = ta.transforms.MelSpectrogram(
            sample_rate = SAMPLE_RATE,
            n_fft = 1024,
            hop_length = 512,
            n_mels = 64
        )

    loss_fn=pt.nn.CrossEntropyLoss()
    
    def _load_emotion_data():
        emotion_metrics = emo_labels if emo_labels else ToneAIMetrics(len(EMOTION_LABELS), device, dataset_name='Emotion Dataset')

        ds_emotion = ToneAudioWaveDataset(
            dataset_file = dataset_used,
            audio_dirs_path = AUDIO_FILE_PATH,
            transformation = melspectogram,
            target_sample_rate = SAMPLE_RATE,
            num_samples = NUM_SAMPLES,
            dataset_type = "emotion",
            device = device,
            use_cache = True,        # Runtime caching enabled after this if changed to true
            save_to_disk = True,
            cache_dir = EMOTION_CACHE_DIR,   # Disk caching enabled if this is uncommented
        )
                 
        emotion_loader = DataLoader(
            ds_emotion,
            shuffle = False,
            pin_memory = (device == "cuda"),
            generator=_g,
        )

        start_time = time.time()
        for data in tqdm(emotion_loader, desc=f"[Uncached][Emotion Model] Loading Data... ", leave=False, file=sys.stderr):
            pass
        end_time = time.time()
        duration = timedelta(seconds=end_time - start_time)
        print(f"[{str(duration).split('.')[0]}][{len(emotion_loader.dataset.cached_data)}/{len(ds_emotion)}][Emotion Model] Finished, cache preprocessing. Now ready to test the cache...")

        emotion_loader.dataset.set_save_to_disk(save_to_disk=False) # USE RAM CACHE METHOD

        # audio_labels is a pandas DataFrame of one-hot rows
        targets = ds_emotion.audio_labels.to_numpy().argmax(axis=1)

        all_idx = np.arange(len(targets))

        # 1) Train (80%) vs Temp (20%), stratified
        train_idx, temp_idx = train_test_split(
            all_idx,
            test_size = 0.2,
            shuffle = True,
            stratify = targets,
            random_state = SEED,
        )

        # 2) Temp (20%) -> Val (10%) + Test (10%), stratified
        temp_targets = targets[temp_idx]
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size = 0.5,
            shuffle = True,
            stratify = temp_targets,
            random_state = SEED,
        )

        # Wrap as subsets (so len(...) reflects the split)
        ds_emotion_train = Subset(ds_emotion, train_idx)
        ds_emotion_val   = Subset(ds_emotion, val_idx)
        ds_emotion_test  = Subset(ds_emotion, test_idx)

        # DataLoaders
        emotion_train_dataloader = DataLoader(
            ds_emotion_train,
            batch_size = batch_size,
            pin_memory=(device == "cuda"),
            shuffle = True,
            generator=_g,
        )

        emotion_val_dataloader = DataLoader(
            ds_emotion_val,
            batch_size = batch_size,
            pin_memory=(device == "cuda"),
            shuffle = False,
            generator=_g,
        )

        emotion_test_dataloader = DataLoader(
            ds_emotion_test,
            batch_size = batch_size,
            pin_memory=(device == "cuda"),
            shuffle = False,
            generator=_g,
        )

        # Test Training Set
        start_time = time.time()

        n = len(ds_emotion)
        n_train = len(emotion_train_dataloader.dataset)
        n_val = len(emotion_val_dataloader.dataset)
        n_test = len(emotion_test_dataloader.dataset)

        for data in tqdm(emotion_train_dataloader, desc=f"[Cached][Emotion Model][TRAINING SET] Loading Data... ", leave=False, file=sys.stderr):
            pass
        end_time = time.time()
        duration = timedelta(seconds=end_time - start_time)
        print(f"[{str(duration).split('.')[0]}][Cached][{len(emotion_train_dataloader.dataset)}|{(n_train/n)*100:.2f}%][Emotion Model][TRAINING SET] Finished loading! Dataset ready for validation set...")

        # Test Validation Set
        start_time = time.time()
        for data in tqdm(emotion_val_dataloader, desc=f"[Cached][Emotion Model][VALIDATION SET] Loading Data... ", leave=False, file=sys.stderr):
            pass
        end_time = time.time()
        duration = timedelta(seconds=end_time - start_time)
        print(f"[{str(duration).split('.')[0]}][Cached][{len(emotion_val_dataloader.dataset)}|{(n_val/n)*100:.2f}%][Emotion Model][VALIDATION SET] Finished loading! Dataset ready for test set...")

        # Test Test Set
        start_time = time.time()
        for data in tqdm(emotion_test_dataloader, desc=f"[Cached][Emotion Model][TEST SET] Loading Data... ", leave=False, file=sys.stderr):
            pass
        end_time = time.time()
        duration = timedelta(seconds=end_time - start_time)
        print(f"[{str(duration).split('.')[0]}][Cached][{n_test}|{(n_test/n)*100:.2f}%][Emotion Model][TEST SET] Finished loading all sets! Dataset ready for model training!")

        return ToneAIDataManger(dataset_used, ds_emotion, ds_emotion_train, ds_emotion_val, ds_emotion_test, emotion_train_dataloader, emotion_val_dataloader, emotion_test_dataloader, emotion_metrics, batch_size, loss_fn, device)
    
    def _load_intensity_data():
        intensity_metrics = inten_labels if inten_labels else ToneAIMetrics(len(INTENSITY_LABELS), device, dataset_name='Intensity Dataset')
        
        ds_intensity = ToneAudioWaveDataset(
            dataset_file = dataset_used,
            audio_dirs_path = AUDIO_FILE_PATH,
            transformation = melspectogram,
            target_sample_rate = SAMPLE_RATE,
            num_samples = NUM_SAMPLES,
            dataset_type = "intensity",
            device = device,
            use_cache = True,        # Runtime caching enabled after this if changed to true
            save_to_disk = True,
            cache_dir = INTENSITY_CACHE_DIR,   # Disk caching enabled if this is uncommented
        )
            
        intensity_loader = DataLoader(
            ds_intensity,
            shuffle = False,
            pin_memory = (device == "cuda"),
            generator=_g,
        )

        start_time = time.time()
        for data in tqdm(intensity_loader, desc=f"[Uncached][Intensity Model] Loading Data... ", leave=False, file=sys.stderr):
            pass
        end_time = time.time()
        duration = timedelta(seconds=end_time - start_time)
        print(f"[{str(duration).split('.')[0]}][{len(intensity_loader.dataset.cached_data)}/{len(ds_intensity)}][Intensity Model] Finished, cache preprocessing. Now ready to test the cache...")

        intensity_loader.dataset.set_save_to_disk(save_to_disk=False) # USE RAM CACHE METHOD

        # audio_labels is a pandas DataFrame of one-hot rows
        targets = ds_intensity.audio_labels.to_numpy().argmax(axis=1)

        all_idx = np.arange(len(targets))

        # 1) Train (80%) vs Temp (20%), stratified
        train_idx, temp_idx = train_test_split(
            all_idx,
            test_size = 0.2,
            shuffle = True,
            stratify = targets,
            random_state = SEED,
        )

        # 2) Temp (20%) -> Val (10%) + Test (10%), stratified
        temp_targets = targets[temp_idx]
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size = 0.5,
            shuffle = True,
            stratify = temp_targets,
            random_state = SEED,
        )

        # Wrap as subsets (so len(...) reflects the split)
        ds_intensity_train = Subset(ds_intensity, train_idx)
        ds_intensity_val   = Subset(ds_intensity, val_idx)
        ds_intensity_test  = Subset(ds_intensity, test_idx)

        # DataLoaders
        intensity_train_dataloader = DataLoader(
            ds_intensity_train,
            batch_size = batch_size,
            pin_memory=(device == "cuda"),
            shuffle = True,
            generator=_g,
        )

        intensity_val_dataloader = DataLoader(
            ds_intensity_val,
            batch_size = batch_size,
            pin_memory=(device == "cuda"),
            shuffle = False,
            generator=_g,
        )

        intensity_test_dataloader = DataLoader(
            ds_intensity_test,
            batch_size = batch_size,
            pin_memory=(device == "cuda"),
            shuffle = False,
            generator=_g,
        )

        # Test Training Set
        start_time = time.time()

        n = len(ds_intensity)
        n_train = len(intensity_train_dataloader.dataset)
        n_val = len(intensity_val_dataloader.dataset)
        n_test = len(intensity_test_dataloader.dataset)

        for data in tqdm(intensity_train_dataloader, desc=f"[Cached][Intensity Model][TRAINING SET] Loading Data... ", leave=False, file=sys.stderr):
            pass
        end_time = time.time()
        duration = timedelta(seconds=end_time - start_time)
        print(f"[{str(duration).split('.')[0]}][Cached][{len(intensity_train_dataloader.dataset)}|{(n_train/n)*100:.2f}%][Intensity Model][TRAINING SET] Finished loading! Dataset ready for validation set...")

        # Test Validation Set
        start_time = time.time()
        for data in tqdm(intensity_val_dataloader, desc=f"[Cached][Intensity Model][VALIDATION SET] Loading Data... ", leave=False, file=sys.stderr):
            pass
        end_time = time.time()
        duration = timedelta(seconds=end_time - start_time)
        print(f"[{str(duration).split('.')[0]}][Cached][{len(intensity_val_dataloader.dataset)}|{(n_val/n)*100:.2f}%][Intensity Model][VALIDATION SET] Finished loading! Dataset ready for test set...")

        # Test Test Set
        start_time = time.time()
        for data in tqdm(intensity_test_dataloader, desc=f"[Cached][Intensity Model][TEST SET] Loading Data... ", leave=False, file=sys.stderr):
            pass
        end_time = time.time()
        duration = timedelta(seconds=end_time - start_time)
        print(f"[{str(duration).split('.')[0]}][Cached][{n_test}|{(n_test/n)*100:.2f}%][Intensity Model][TEST SET] Finished loading all sets! Dataset ready for model training!")

        return ToneAIDataManger(dataset_used, ds_intensity, ds_intensity_train, ds_intensity_val, ds_intensity_test, intensity_train_dataloader, intensity_val_dataloader, intensity_test_dataloader, intensity_metrics, batch_size, loss_fn, device)
        
    if type in ('emotion',  'emo', 'e'):
        return _load_emotion_data()
    elif type in ('intensity', 'inten', 'i'):
        return _load_intensity_data()
    else:
        return _load_emotion_data(), _load_intensity_data()

    

def print_dataset_stats(pdata: ToneAIDataManger):
    print_split_class_counts(pdata.ds_emotion, pdata.ds_emotion_train, EMOTION_LABELS, "TRAIN")
    print('\n')
    print_split_class_counts(pdata.ds_emotion, pdata.ds_emotion_val, EMOTION_LABELS, "VAL")
    print('\n')
    print_split_class_counts(pdata.ds_emotion, pdata.ds_emotion_test, EMOTION_LABELS, "TEST")
