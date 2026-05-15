"""Real-time microphone capture for ToneAI demo.

Streams audio from the default input device in fixed-size chunks.
Each chunk is a numpy float32 array of shape (num_samples,) at SAMPLE_RATE.
"""

import queue
import numpy as np
import sounddevice as sd
from toneai_config import SECS_CAPTURED

# Must match the model's expected input
SAMPLE_RATE = 16_000       # Hz
CHUNK_DURATION = SECS_CAPTURED         # seconds per inference window
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_DURATION  # 64 000 samples


class AudioCapture:
    """Captures microphone audio and yields fixed-length chunks.

    Usage:
        capture = AudioCapture()
        capture.start()
        for chunk in capture:   # blocks until next chunk is ready
            process(chunk)
        capture.stop()

    Or as a context manager:
        with AudioCapture() as capture:
            for chunk in capture:
                process(chunk)
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, chunk_samples: int = CHUNK_SAMPLES):
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._buffer = np.empty(0, dtype=np.float32)
        self._stream: sd.InputStream | None = None

    # ------------------------------------------------------------------
    # Stream lifecycle
    # ------------------------------------------------------------------

    def start(self):
        """Open the microphone stream."""
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        """Close the microphone stream."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()

    # ------------------------------------------------------------------
    # Iteration — yields one chunk at a time
    # ------------------------------------------------------------------

    def __iter__(self):
        return self

    def __next__(self) -> np.ndarray:
        """Block until a full chunk (chunk_samples frames) is available."""
        while True:
            # Drain the queue into the rolling buffer
            while not self._queue.empty():
                incoming = self._queue.get_nowait()
                self._buffer = np.concatenate([self._buffer, incoming])

            if len(self._buffer) >= self.chunk_samples:
                chunk = self._buffer[: self.chunk_samples].copy()
                self._buffer = self._buffer[self.chunk_samples :]
                return chunk

            # Wait briefly for more data
            incoming = self._queue.get()
            self._buffer = np.concatenate([self._buffer, incoming])

    # ------------------------------------------------------------------
    # Internal sounddevice callback
    # ------------------------------------------------------------------

    def _callback(self, indata: np.ndarray, frames: int, time, status):
        """Called by sounddevice on every audio block."""
        if status:
            print(f"[AudioCapture] stream status: {status}")
        self._queue.put(indata[:, 0].copy())  # flatten to mono
