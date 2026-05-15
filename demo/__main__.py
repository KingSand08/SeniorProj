"""Run the ToneAI demo.

    cd ToneAI
    .venv/bin/python -m demo              # real models (default)
    .venv/bin/python -m demo --port 8080
    .venv/bin/python -m demo --mock       # mock model for testing
"""

import argparse
import torchaudio.transforms as T

from .model import CNNEmotionModel, LSTMIntensityModel, MockEmotionModel
from .input.audio_processor import AudioProcessor, SAMPLE_RATE
from .model.predictor import Predictor
from .application import run

parser = argparse.ArgumentParser(description="ToneAI emotion recognition demo")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--mock", action="store_true", help="Use mock model instead of trained weights")
args = parser.parse_args()

mel = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=512, n_mels=64)
processor = AudioProcessor(transformation=mel)

if args.mock:
    model = MockEmotionModel()
    intensity_model = None
else:
    print("Loading CNN emotion model…")
    model = CNNEmotionModel()
    print("Loading LSTM intensity model…")
    intensity_model = LSTMIntensityModel()

predictor = Predictor(model=model, processor=processor, intensity_model=intensity_model)

print(f"Starting ToneAI demo at http://{args.host}:{args.port}")
run(predictor=predictor, host=args.host, port=args.port)
