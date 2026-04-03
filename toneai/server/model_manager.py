import sys
from pathlib import Path
import torch as pt
ROOT_DIR = Path.cwd().resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import toneai.ml.models as tmodel


# Define Constants
EMO_MODEL_PATH = ROOT_DIR / "models" / "emo_state.pt"
INTEN_MODEL_PATH = ROOT_DIR / "models" / "inten_state.pt"


class ModelManager():
    def __init__(self, model_class: tmodel, emo_model_path = EMO_MODEL_PATH, inten_model_path = INTEN_MODEL_PATH):
        # Load Models
        emo_model = model_class
        emo_model.load_state_dict(pt.load(emo_model_path, weights_only=True))
        emo_model.eval()

        inten_model = tmodel.CNNNetwork()
        inten_model.load_state_dict(pt.load(inten_model_path, weights_only=True))
        inten_model.eval()
        
        # Set model
        self._emo_model = emo_model
        self._inten_model = emo_model
    
    def forward(audio_data):
        emo