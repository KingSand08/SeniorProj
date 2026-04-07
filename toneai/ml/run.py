from pathlib import Path
import shutil
from typing import Literal
from itertools import combinations
from tqdm.auto import tqdm

from toneai.ml.testing import ToneAIOptunaTest
import toneai.ml.models as tmodels
from toneai.ml.loader import load_data, ToneAIDataManger
from toneai_config import CODES, EMOTION_LABELS, MIN_EMOTIONS


ROOT_DIR = Path(__file__).resolve().parent.parent.parent

def test_gen(dir_name: str, db_name: str, model: tmodels, n_batch_size:int, pdata: ToneAIDataManger, custom_test_name: str = None):
    if custom_test_name:
        return ToneAIOptunaTest(ROOT_DIR / "labs" / dir_name / "stats" / db_name, f"n1_b{n_batch_size}_{custom_test_name}", pdata, model)
    else:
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
    width = shutil.get_terminal_size(fallback=(140, 1)).columns
    
    print('^' * width)
    print(f"  Model:        {model_test._model_type.__name__}")
    print(f"  Study:        {model_test.e_study_name}")
    print(f"  Epochs:       {en}  |  Patience: {pn}  |  Trials: {tn}  |  Batch Size: {model_test.tdata.batch_size}")
    print('V' * width)
    
    model_test.set_epoch_n(en)
    model_test.set_patience_n(pn)
    model_test.start_emo_testing(trial_n=tn)
    model_test.set_epoch_n(en)
    model_test.set_patience_n(pn)
    model_test.start_emo_testing(trial_n = tn)
    
def emotion_label_test(avoid_list: list[str], epoch_n: int, patience_n: int, trial_n: int, dir_name: str, model: tmodels, n_batch_size: int, treaded_status: bool):
    combo_list = []
    for k in range(8, len(EMOTION_LABELS) + 1):
        combo_list.extend(list(combinations(EMOTION_LABELS, k)))

    for emo_set in tqdm(combo_list, desc=f"Emotion Sets Trained (k>={MIN_EMOTIONS})"):
        included = list(emo_set)
        excluded = [e for e in EMOTION_LABELS if e not in included]

        print(f"{'EMOTIONS USED:':<18}", end="")
        for emotion in included:
            print(f"{emotion:<10}", end="")
        print()

        set_name = "-".join(CODES[e] for e in included)

        if set_name in avoid_list:
            print("already completed!")
            continue

        DATASET_PATH = ROOT_DIR / "datasets" / "categories" / "emotion_combinations" / "norm" / f"data_n_1_{set_name}.xlsx"
        OPTUNA_DB_NAME = f"optuna_emotion_simple"

        pdata = load_data('e', DATASET_PATH, enable_threads=treaded_status, batch_size=n_batch_size)
        emotest = test_gen(dir_name, OPTUNA_DB_NAME, model, n_batch_size, pdata, f"_{set_name}")
        test_run(emotest, epoch_n, patience_n, trial_n)

        width = shutil.get_terminal_size(fallback=(140, 1)).columns
        print(('=' * width + '\n') * 5)

def all_emotion_label_test(avoid_list: list[str], epoch_n: int, patience_n: int, trial_n: int, n_batch_size: int, treaded_status: bool):
    for dir_name, model in [("CNN", tmodels.CNNNetwork), ("FNN", tmodels.FNNModel), ("RNN", tmodels.RNNModel), ("GRU", tmodels.GRUModel), ("LSTM", tmodels.LSTMModel), ("Attention", tmodels.AttentionModel), ("YamNet", tmodels.YamNetHeadModel)]:
        emotion_label_test(avoid_list, epoch_n, patience_n, trial_n, dir_name, model, n_batch_size, treaded_status)

def batch_test(epoch_n: int, patience_n: int, trial_n: int, n_batch_size: int, db_path: Path, db_name: str, threaded_status: bool):
    tests = preprocess('e', n_batch_size, db_path, db_name, threaded_status)
    for t in tests:
        test_run(t, epoch_n, patience_n, trial_n)

def all_batch_tests(batch_configs: list[tuple[int, int, int, int]], db_path: Path, db_name: str, threaded_status: bool):
    """
    batch_configs: list of (batch_size, epoch_n, patience_n, trial_n)
    """
    for bs, en, pn, tn in batch_configs:
        batch_test(en, pn, tn, bs, db_path, db_name, threaded_status)

def all_batch_emotion_label_tests(avoid_list: list[str], batch_configs: list[tuple[int, int, int, int]], threaded_status: bool):
    """
    batch_configs: list of (batch_size, epoch_n, patience_n, trial_n)
    """
    for bs, en, pn, tn in batch_configs:
        all_emotion_label_test(avoid_list, en, pn, tn, bs, threaded_status)