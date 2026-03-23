import os
import threading
import torch as pt
import torchaudio as ta
from torch.utils.data import Dataset
import pandas as pd
from abc import ABC, abstractmethod
from pathlib import PosixPath
from typing import Optional

"""Audio dataset classes for ToneAI (PyTorch + Torchaudio).

This module defines a base :class:`ToneAudioDataset` that loads metadata from an
Excel spreadsheet and provides a PyTorch Dataset interface with optional caching:

- **RAM cache** (stores computed tensors in memory)
- **Disk cache** (stores computed tensors to ``.pt`` files on disk)

The dataset reads an audio file path from the spreadsheet (by joining
``audio_dirs_path`` with dataset/subfolder and filename columns) and returns a
tuple ``(data, label)`` where:

- ``data`` is produced by a subclass implementation of :meth:`_compute_`
- ``label`` is a float tensor containing one-hot (or multi-hot) targets

A concrete implementation :class:`ToneAudioWaveDataset` is provided, which loads
audio waveforms using ``torchaudio.load`` and applies standard preprocessing:
resample, mono mixdown, cut, right-pad, and a provided transformation
(e.g., MelSpectrogram).

Notes:
    - This module assumes the Excel file contains columns arranged such that
      label columns start at index 3 (0-based) for emotions and at index 12 for
      intensities, matching the user's dataset format.
    - Targets are returned as ``float32`` tensors as written; if your loss
      expects class indices (e.g., CrossEntropyLoss), convert one-hot labels
      to indices with ``label.argmax(dim=-1)`` in your training loop.

"""

class ToneAudioDataset(Dataset, ABC):
    """Abstract ToneAI audio dataset with optional RAM and disk caching.

    This dataset reads metadata from an Excel file and produces (data, label)
    pairs. Concrete subclasses must implement :meth:`_compute_` to transform an
    audio file path into a model-ready tensor.

    Caching strategy (in order):
        1. **RAM cache** (if ``use_cache=True`` and sample already cached)
        2. **Disk cache** (if ``save_to_disk=True`` and cache file exists)
        3. **Compute** from source, then optionally save to disk and/or RAM

    Args:
        - dataset_file (str): Path to the Excel file containing dataset metadata.
        - audio_dirs_path (str): Root path containing audio directories.
            The final audio file path is assembled by joining:
            ``audio_dirs_path / <dataset_subdir> / <filename>`` based on the
            spreadsheet contents.
        - transformation (torchaudio.transforms.Transform): Transform applied to
            processed waveform (e.g., ``ta.transforms.MelSpectrogram``).
        vtarget_sample_rate (int): Desired sample rate after resampling.
        - num_samples (int): Target number of samples for cut/pad operations.
        - device (torch.device, optional): Torch device used for returned tensors
            and/or future extension. Defaults to ``'cpu'``.
        - dataset_type (str, optional): Which label slice to use from the Excel
            file. Supported values:
            - ``"emotion"``: uses columns ``3:12`` (9 emotion classes)
            - ``"intensity"``: uses columns ``12:`` (3 intensity classes)
            Defaults to ``"emotion"``.
        - use_cache (bool, optional): If True, cache computed tensors in RAM.
            Defaults to False.
        - save_to_disk (bool, optional): If True, cache computed tensors to disk
            as ``.pt`` files. Defaults to False.
        - cache_dir (str, optional): Directory for disk cache. If provided, it is
            created if missing. Defaults to None.

    Raises:
        ValueError: If ``dataset_type`` is not ``"emotion"`` or ``"intensity"``.

    Attributes:
        - audio_df (pandas.DataFrame): Loaded metadata table from the Excel file.
        - audio_labels (pandas.DataFrame): Slice of label columns determined by
            ``dataset_type``.
        - audio_dir (str): Root directory containing audio files.
        - device (torch.device): Device associated with this dataset instance.
        - transformation (torchaudio transform): Transform applied to waveform.
        - target_sample_rate (int): Target sample rate for resampling.
        - num_samples (int): Target number of samples for cut/pad.
        - cached_data (dict[str, torch.Tensor]): In-memory cached data tensors keyed by Excel ID.
        - cached_labels (dict[str, torch.Tensor]): In-memory cached label tensors keyed by Excel ID.
        - use_cache (bool): Whether RAM caching is enabled.
        - save_to_disk (bool): Whether disk caching is enabled.
        - cache_dir (str | None): Disk cache directory.
        - semaphore (threading.Semaphore): Limits concurrent disk I/O operations.

    """
    def __init__(self, dataset_file: PosixPath, audio_dirs_path: PosixPath, transformation: Optional[ta.transforms.MelSpectrogram], target_sample_rate: int, num_samples: int, device: pt.device = 'cpu', dataset_type: str = 'emotion', use_cache: bool = False, save_to_disk: bool = False, cache_dir: PosixPath = None):
        self.audio_df = pd.read_excel(dataset_file, skiprows=[0])
        if dataset_type == 'emotion':
            self.audio_labels = self.audio_df.iloc[:, 3:12]  # Emotion classes (9): Neutral, Joy, Trust, Fear, Surprise, Sadness, Disgust, Anger, Anticipation
        elif dataset_type == 'intensity':
            self.audio_labels = self.audio_df.iloc[:, 12:]   # Intensity classes (3): I1, I2, I3
        else:
            raise ValueError(f"Invalid dataset_type: {dataset_type}, should either be 'emotion' or 'intensity'.")
        self.audio_dir = audio_dirs_path
        self.device = device
        self.transformation = transformation
        # self.transformation=transformation.to(device)
        self.target_sample_rate = target_sample_rate
        self.num_samples = num_samples

        # CHANGED: use dict caches keyed by Excel ID (not dataset idx)
        self.cached_data = {}
        self.cached_labels = {}

        self.use_cache = use_cache
        self.save_to_disk = save_to_disk
        self.cache_dir = cache_dir
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
        self.semaphore = threading.Semaphore(4000)

    def __len__(self):
        """Returns the number of samples in the dataset.

        Returns:
            int: Number of rows in the underlying metadata DataFrame.

        """
        return len(self.audio_df)

    def __getitem__(self, idx):
        """Loads (or retrieves from cache) the sample at the given index.

        This method returns a tuple ``(data, label)``. The returned `data`
        is produced by :meth:`_compute_` unless already cached.

        Notes:
            Caching order:
                1) RAM cache (if enabled)
                2) Disk cache (if enabled and file exists)
                3) Compute from source, then optionally save to disk and/or RAM

            Disk cache format:
                Each sample is stored as ``<cache_dir>/<excel_id>.pt`` containing:
                ``{"data": <tensor>, "label": <tensor>}``.
        
        Args:
            - idx (int): Index of the sample to retrieve.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``(data, label)`` where:
                - ``data`` is the computed feature tensor (shape depends on subclass)
                - ``label`` is a float tensor of labels from the spreadsheet row

        """
        # CHANGED: cache key is Excel ID (column 0), not idx
        raw_excel_id = self.audio_df.iloc[idx, 0]
        if pd.isna(raw_excel_id):
            raise ValueError(f"Excel ID is missing/NaN at dataset idx={idx}; cannot cache by ID.")

        # Normalize common Excel numeric IDs like 123.0 -> 123 for stable filenames/keys
        if isinstance(raw_excel_id, float) and raw_excel_id.is_integer():
            raw_excel_id = int(raw_excel_id)

        cache_id = str(raw_excel_id).strip()
        if cache_id == "":
            raise ValueError(f"Excel ID is empty at dataset idx={idx}; cannot cache by ID.")

        # Make disk filename safe while preserving the ID-based keying intent
        safe_cache_id = cache_id.replace(os.sep, "_")
        if os.altsep:
            safe_cache_id = safe_cache_id.replace(os.altsep, "_")

        # 0) Precompute disk path once (safe: can be None)
        cache_path = os.path.join(self.cache_dir, f"{safe_cache_id}.pt") if self.cache_dir else None

        # 1) RAM cache FIRST (if enabled and already present)
        if self.use_cache and cache_id in self.cached_data:
            return self.cached_data[cache_id], self.cached_labels[cache_id]

        # 2) DISK cache SECOND (if enabled and file exists)
        if self.save_to_disk and cache_path is not None and os.path.exists(cache_path):
            with self.semaphore:
                cached = pt.load(cache_path, map_location="cpu")
            data = cached["data"]
            label = cached["label"]

            # If RAM cache is enabled, store it for next time (by Excel ID)
            if self.use_cache:
                self.cached_data[cache_id] = data
                self.cached_labels[cache_id] = label

            return data, label

        # 3) COMPUTE from source (not in RAM, not on disk)
        #    - optionally save to disk
        #    - optionally cache in RAM
        auido_file_path = os.path.join(
            self.audio_dir,
            self.audio_df.iloc[idx, 1],
            self.audio_df.iloc[idx, 2],
        )
        label = pt.tensor(self.audio_labels.iloc[idx].values, dtype=pt.float32)

        computed_data = self._compute_(auido_file_path)

        # 3.1) SAVE TO DISK if enabled AFTER COMPUTE
        if self.save_to_disk and cache_path is not None and not os.path.exists(cache_path):
            with self.semaphore:
                # Double-check inside the semaphore to avoid two writers racing
                if not os.path.exists(cache_path):
                    pt.save({"data": computed_data, "label": label}, cache_path)

        # 3.2) SAVE TO CACHE if enabled AFTER COMPUTE
        if self.use_cache:
            self.cached_data[cache_id] = computed_data
            self.cached_labels[cache_id] = label

        return computed_data, label

    def set_use_cache(self, use_cache):
        """Enables/disables RAM caching and clears cache when disabling.

        Args:
            - use_cache (bool): Whether to enable RAM caching.

        """
        if not use_cache:
            # CHANGED: dict caches keyed by Excel ID
            self.cached_data = {}
            self.cached_labels = {}
        self.use_cache = use_cache

    def set_save_to_disk(self, save_to_disk):
        """Enables/disables disk caching.

        Args:
            - save_to_disk (bool): Whether to enable saving computed samples to disk.

        """
        self.save_to_disk = save_to_disk

    def _resample(self, waveform, sample_rate):
        """Resamples a waveform tensor to the target sample rate.

        Args:
            - waveform (torch.Tensor): Audio waveform tensor of shape ``(channels, time)``.
            - sample_rate (int): Original sample rate of the waveform.

        Returns:
            torch.Tensor: Resampled waveform.

        """
        # used to handle sample rate
        resampler = ta.transforms.Resample(sample_rate, self.target_sample_rate)
        return resampler(waveform)

    def _mix_down(self, waveform):
        """Converts multi-channel audio to mono by averaging channels.

        Args:
            - waveform (torch.Tensor): Audio waveform tensor of shape ``(channels, time)``.

        Returns:
            torch.Tensor: Mono waveform of shape ``(1, time)``.

        """
        # used to handle channels
        waveform = pt.mean(waveform, dim=0, keepdim=True)
        return waveform

    def _cut(self, waveform):
        """Truncates the waveform to ``num_samples`` if it is longer.

        Args:
            - waveform (torch.Tensor): Waveform tensor of shape ``(1, time)``.

        Returns:
            torch.Tensor: Truncated waveform with at most ``num_samples`` samples.

        """
        # cuts the waveform if it has more than certain samples
        if waveform.shape[1] > self.num_samples:
            waveform = waveform[:, :self.num_samples]
        return waveform

    def _right_pad(self, waveform):
        """Right-pads the waveform with zeros up to ``num_samples`` if shorter.

        Args:
            - waveform (torch.Tensor): Waveform tensor of shape ``(1, time)``.

        Returns:
            torch.Tensor: Padded waveform with exactly ``num_samples`` samples.

        """
        signal_length = waveform.shape[1]
        if signal_length < self.num_samples:
            num_padding = self.num_samples - signal_length
            last_dim_padding = (0, num_padding)  # first arg for left second for right padding. Make a list of tuples for multi dim
            waveform = pt.nn.functional.pad(waveform, last_dim_padding)
        return waveform

    @abstractmethod
    def _compute_(self, auido_file_path: str) -> pt.Tensor:
        """Computes a feature tensor from an audio file path.

        Concrete subclasses must implement this method.

        Args:
            - auido_file_path (str): Absolute or relative path to the audio file.

        Returns:
            torch.Tensor: Feature tensor computed from the audio file.

        Raises:
            NotImplementedError: Always, unless overridden in a subclass.

        """
        raise NotImplementedError


class ToneAudioWaveDataset(ToneAudioDataset):
    """Concrete ToneAudioDataset that returns transformed waveform features.

    This implementation loads audio with ``torchaudio.load``, performs standard
    preprocessing (resample, mono mixdown, cut, pad), and then applies the
    provided ``transformation`` (e.g., MelSpectrogram).

    Args:
        - dataset_file (str): Path to the Excel file containing dataset metadata.
        - audio_dirs_path (str): Root path containing audio directories.
        - transformation (torchaudio.transforms.Transform): Transform applied after
            preprocessing (e.g., ``ta.transforms.MelSpectrogram``).
        - target_sample_rate (int): Desired sample rate after resampling.
        - num_samples (int): Target number of samples for cut/pad operations.
        - device (torch.device, optional): Target device for future extension.
            Defaults to ``'cpu'``.
        - dataset_type (str, optional): ``"emotion"`` or ``"intensity"`` label slice.
            Defaults to ``"emotion"``.
        - use_cache (bool, optional): Enable RAM caching. Defaults to False.
        - save_to_disk (bool, optional): Enable disk caching. Defaults to False.
        - cache_dir (str, optional): Directory for disk caching. Defaults to None.

    """
    def __init__(self, dataset_file: str, audio_dirs_path: str, transformation: Optional[ta.transforms.MelSpectrogram], target_sample_rate: int, num_samples: int, device: pt.device = 'cpu', dataset_type: str = 'emotion', use_cache: bool = False, save_to_disk: bool = False, cache_dir: str = None):
        super().__init__(dataset_file, audio_dirs_path, transformation, target_sample_rate, num_samples, device, dataset_type, use_cache, save_to_disk, cache_dir)

    def _compute_(self, auido_file_path: str) -> pt.Tensor:
        """Loads an audio file and returns transformed features.

        Args:
            - auido_file_path (str): Path to the audio file to load.

        Returns:
            torch.Tensor: Transformed feature tensor (e.g., MelSpectrogram output).

        """
        waveform, sample_rate = ta.load(auido_file_path)
        waveform = self._resample(waveform, sample_rate)
        waveform = self._mix_down(waveform)
        waveform = self._cut(waveform)
        waveform = self._right_pad(waveform)
        if self.transformation is not None:
            waveform = self.transformation(waveform)
        return waveform