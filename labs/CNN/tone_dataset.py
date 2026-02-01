import os
import threading
from queue import Queue
import torch as pt
import torchaudio as ta
from torch.utils.data import Dataset, DataLoader
import pandas as pd

class ToneAudioDataset(Dataset):
    def __init__(self, dataset_file, audio_dirs_path, transformation, target_sample_rate, num_samples, device='cpu', dataset_type='emotion', use_cache = False, save_to_disk = False, cache_dir=None):
        self.audio_df = pd.read_excel(dataset_file, skiprows=[0])
        if dataset_type == 'emotion':
            self.audio_labels = self.audio_df.iloc[:, 3:12]  #   Emotion classes (9): Neutral, Joy, Trust, Fear, Surprise, Sadness, Disgust, Anger, Anticipation
        elif dataset_type == 'intensity':
            self.audio_labels = self.audio_df.iloc[:, 12:]   # Intensity classes (3): I1, I2, I3
        else:
            raise ValueError(f"Invalid dataset_type: {dataset_type}, should either be 'emotion' or 'intensity'.")
        self.audio_dir = audio_dirs_path
        self.device=device
        self.transformation=transformation
        # self.transformation=transformation.to(device)
        self.target_sample_rate=target_sample_rate
        self.num_samples=num_samples
        self.cached_waveforms = []
        self.cached_labels = []
        self.use_cache = use_cache
        self.save_to_disk = save_to_disk
        self.cache_dir = cache_dir
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
        self.semaphore = threading.Semaphore(4000)

    def __len__(self):
        # Returns the length of the audio dataset
        return len(self.audio_df)
            
    def __getitem__(self, idx):
        # 0) Precompute disk path once (safe: can be None)
        cache_path = os.path.join(self.cache_dir, f"{idx:06d}.pt") if self.cache_dir else None
    
        # 1) RAM cache FIRST (if enabled and already present)
        if self.use_cache:
            # If we've already cached up to idx, return it immediately
            if idx < len(self.cached_waveforms):
                return self.cached_waveforms[idx], self.cached_labels[idx]
    
        # 2) DISK cache SECOND (if enabled and file exists)
        #    - use semaphore to avoid hitting fd limits / concurrent open storms
        #    - optionally populate RAM cache
        if self.save_to_disk and cache_path is not None and os.path.exists(cache_path):
            with self.semaphore:
                cached = pt.load(cache_path, map_location="cpu")
            waveform = cached["waveform"]
            label = cached["label"]
    
            # If RAM cache is enabled, store it for next time
            if self.use_cache:
                self.cached_waveforms.append(waveform)
                self.cached_labels.append(label)
    
            return waveform, label
    
        # 3) COMPUTE from source (not in RAM, not on disk)
        #    - optionally save to disk
        #    - optionally cache in RAM
        auido_file_path = os.path.join(
            self.audio_dir,
            self.audio_df.iloc[idx, 2],
            self.audio_df.iloc[idx, 1],
        )
        label = pt.tensor(self.audio_labels.iloc[idx].values, dtype=pt.float32)
    
        waveform, sample_rate = ta.load(auido_file_path)
        waveform = self._resample(waveform, sample_rate)
        waveform = self._mix_down(waveform)
        waveform = self._cut(waveform)
        waveform = self._right_pad(waveform)
        waveform = self.transformation(waveform)
    
        # Save to disk if requested
        if self.save_to_disk and cache_path is not None and not os.path.exists(cache_path):
            with self.semaphore:
                # Double-check inside the semaphore to avoid two writers racing
                if not os.path.exists(cache_path):
                    pt.save({"waveform": waveform, "label": label}, cache_path)
    
        # Save to RAM if requested
        if self.use_cache:
            self.cached_waveforms.append(waveform)
            self.cached_labels.append(label)
    
        return waveform, label

    def set_use_cache(self, use_cache):
        if not use_cache:
            self.cached_waveforms = []
            self.cached_labels = []
        self.use_cache = use_cache

    def set_save_to_disk(self, save_to_disk):
        self.save_to_disk = save_to_disk

    def _resample(self,waveform,sample_rate):
        # used to handle sample rate
        resampler=ta.transforms.Resample(sample_rate,self.target_sample_rate)
        return resampler(waveform)

    def _mix_down(self,waveform):
        # used to handle channels
        waveform=pt.mean(waveform,dim=0,keepdim=True)
        return waveform

    def _cut(self,waveform):
        # cuts the waveform if it has more than certain samples
        if waveform.shape[1]>self.num_samples:
            waveform=waveform[:,:self.num_samples]
        return waveform

    def _right_pad(self,waveform):
        # pads the waveform if it has less than certain samples
        signal_length=waveform.shape[1]
        if signal_length<self.num_samples:
            num_padding=self.num_samples-signal_length
            last_dim_padding=(0,num_padding) # first arg for left second for right padding. Make a list of tuples for multi dim
            waveform=pt.nn.functional.pad(waveform,last_dim_padding)
        return waveform


