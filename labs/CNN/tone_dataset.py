import os
import torch as pt
import torchaudio as ta
from torch.utils.data import Dataset
import pandas as pd

class ToneAudioDataset(Dataset):
    def __init__(self, dataset_file, audio_dirs_path, transformation, target_sample_rate, num_samples, device='cpu', dataset_type='emotion', use_cache = False):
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

    def __len__(self):
        # Returns the length of the audio dataset
        return len(self.audio_df)

    def __getitem__(self, idx):
        if not self.use_cache:
            # Applies transformations on each audio file and applies the necessary torch audio melspec functions
            auido_file_path = os.path.join(self.audio_dir, self.audio_df.iloc[idx, 2], self.audio_df.iloc[idx, 1]) # Returns the file path as ([audio set root location]/[dataset]/[file name])
            label = pt.tensor(self.audio_labels.iloc[idx].values, dtype=pt.float32)
    
            waveform,sample_rate=ta.load(auido_file_path) #(num_channels,samples) -> (1,samples) makes the waveform mono
            waveform=waveform
            # waveform=waveform.to(self.device)
    
            waveform=self._resample(waveform,sample_rate)
            waveform=self._mix_down(waveform)
            waveform=self._cut(waveform)
            waveform=self._right_pad(waveform)
            waveform=self.transformation(waveform)

            self.cached_waveforms.append(waveform)
            self.cached_labels.append(label)
        else:
            waveform = self.cached_waveforms[idx]
            label = self.cached_labels[idx]
        return waveform, label

    def set_use_cache(self, use_cache):
        if not use_cache:
            self.cached_waveforms = []
            self.cached_labels = []
        self.use_cache = use_cache

    def _resample(self,waveform,sample_rate):
        # used to handle sample rate
        resampler=ta.transforms.Resample(sample_rate,self.target_sample_rate)
        # resampler=ta.transforms.Resample(sample_rate,self.target_sample_rate).to(self.device)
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