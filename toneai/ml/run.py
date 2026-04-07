from pathlib import Path
from typing import Literal
from toneai.ml.testing import ToneAIOptunaTest
import toneai.ml.models as tmodels
from toneai.ml.loader import load_data, ToneAIDataManger


ROOT_DIR = Path(__file__).resolve().parent.parent.parent

def test_gen(dir_name: str, db_name: str, model, n_batch_size:int, pdata: ToneAIDataManger):
    return ToneAIOptunaTest(ROOT_DIR / "labs" / dir_name / "stats" / db_name, f"n1_b{n_batch_size}", pdata, model)

def preprocess(type: Literal['emotion', 'emo', 'e', 'intensity', 'inten' , 'i', 'both', 'b'], n_batch_size: int, db_path: Path, db_name: str, treaded_status: bool):
    # Load Dataset at set batch size
    pdata = load_data(type, db_path, enable_threads = treaded_status, batch_size = n_batch_size)
    
    # Create ToneAI Optuna Test Classes Per Model
    cnn_emotest = test_gen("CNN", db_name, tmodels.CNNNetwork, n_batch_size, pdata)
    fnn_emotest = test_gen("FNN", db_name, tmodels.FNNModel, n_batch_size, pdata)
    rnn_emotest = test_gen("RNN", db_name, tmodels.RNNModel, n_batch_size, pdata)
    gru_emotest = test_gen("GRU", db_name, tmodels.GRUModel, n_batch_size, pdata)
    lstm_emotest = test_gen("LSTM", db_name, tmodels.LSTMModel, n_batch_size, pdata)
    attention_emotest = test_gen("Attention", db_name, tmodels.AttentionModel, n_batch_size, pdata)
    yamnet_emotest = test_gen("YamNet", db_name, tmodels.YamNetHeadModel, n_batch_size, pdata)
    
    return cnn_emotest, fnn_emotest, rnn_emotest, gru_emotest, lstm_emotest, attention_emotest, yamnet_emotest

def test_run(model_test: ToneAIOptunaTest, en: int, pn: int, tn: int):
    model_test.set_epoch_n(en)
    model_test.set_patience_n(pn)
    model_test.start_emo_testing(trial_n = tn)