from pathlib import Path
import shutil
from typing import Literal
from itertools import combinations
from tqdm.auto import tqdm
import torch as pt

from toneai.ml.testing import ToneAIOptunaTest
import toneai.ml.models as tmodels
from toneai.ml.loader import load_data, ToneAIDataManger
from toneai.ml.training import ToneAITrainingResults, train, train_header
from toneai_config import CODES, EMOTION_LABELS, INTENSITY_LABELS, MIN_EMOTIONS, MIN_INTENSITIES, I_CODES, MODELS_DIR


ROOT_DIR = Path(__file__).resolve().parent.parent.parent

def test_gen(dir_name: str, db_name: str, model: tmodels, n_batch_size:int, pdata: ToneAIDataManger, custom_study_name: str = None):
    if custom_study_name:
        return ToneAIOptunaTest(ROOT_DIR / "labs" / dir_name / "stats" / db_name, f"n1_b{n_batch_size}_{custom_study_name}", pdata, model)
    else:
        return ToneAIOptunaTest(ROOT_DIR / "labs" / dir_name / "stats" / db_name, f"n1_b{n_batch_size}", pdata, model)

def multi_preprocess(test_type: Literal['emotion', 'emo', 'e', 'intensity', 'inten' , 'i', 'both', 'b'], n_batch_size: int, db_path: Path, db_name: str, threaded_status: bool):
    # Load Dataset at set batch size
    pdata = load_data(test_type, db_path, enable_threads = threaded_status, batch_size = n_batch_size)
    
    # Create ToneAI Optuna Test Classes Per Model
    simple_cnn_test = test_gen("SimpleCNN", db_name, tmodels.SimpleCNNNetwork, n_batch_size, pdata)
    cnn_test = test_gen("CNN", db_name, tmodels.CNNNetwork, n_batch_size, pdata)
    fnn_test = test_gen("FNN", db_name, tmodels.FNNModel, n_batch_size, pdata)
    rnn_test = test_gen("RNN", db_name, tmodels.RNNModel, n_batch_size, pdata)
    gru_test = test_gen("GRU", db_name, tmodels.GRUModel, n_batch_size, pdata)
    lstm_test = test_gen("LSTM", db_name, tmodels.LSTMModel, n_batch_size, pdata)
    attention_test = test_gen("Attention", db_name, tmodels.AttentionModel, n_batch_size, pdata)
    yamnet_test = test_gen("YamNet", db_name, tmodels.YamNetHeadModel, n_batch_size, pdata)
    
    return simple_cnn_test, cnn_test, fnn_test, rnn_test, gru_test, lstm_test, attention_test, yamnet_test
    # return simple_cnn_test, cnn_test, fnn_test, rnn_test
    # return gru_test, lstm_test, attention_test, yamnet_test
    # return yamnet_test

def shrink_perturb(state_dict: dict, lamda: float = 0.5, sigma: float = 0.01) -> dict:
    """Apply shrink-and-perturb to a state dict (Ash & Adams, NeurIPS 2020).
    
    Args:
        state_dict: Model state dict to perturb.
        lamda: Shrink factor (0 to 1). Lower = more perturbation.
        sigma: Gaussian noise standard deviation.
    
    Returns:
        Perturbed state dict.
    """
    perturbed = {}
    for name, param in state_dict.items():
        if 'weight' in name:
            perturbed[name] = (lamda * param) + pt.normal(0.0, sigma, size=param.shape)
        else:
            perturbed[name] = param  # biases unchanged
    return perturbed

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

    
def emotion_label_test(avoid_list: list[str], epoch_n: int, patience_n: int, trial_n: int, dir_name: str, model: tmodels, n_batch_size: int, threaded_status: bool):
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

        pdata = load_data('e', DATASET_PATH, enable_threads=threaded_status, batch_size=n_batch_size)
        emotest = test_gen(dir_name, OPTUNA_DB_NAME, model, n_batch_size, pdata, f"_{set_name}")
        test_run(emotest, epoch_n, patience_n, trial_n)

        width = shutil.get_terminal_size(fallback=(140, 1)).columns
        print(('=' * width + '\n') * 5)


def all_emotion_label_test(avoid_list: list[str], epoch_n: int, patience_n: int, trial_n: int, n_batch_size: int, threaded_status: bool):
    for dir_name, model in [("SimpleCNN", tmodels.SimpleCNNNetwork), ("CNN", tmodels.CNNNetwork), ("FNN", tmodels.FNNModel), ("RNN", tmodels.RNNModel), ("GRU", tmodels.GRUModel), ("LSTM", tmodels.LSTMModel), ("Attention", tmodels.AttentionModel), ("YamNet", tmodels.YamNetHeadModel)]:
        emotion_label_test(avoid_list, epoch_n, patience_n, trial_n, dir_name, model, n_batch_size, threaded_status)


def all_intensity_label_test(avoid_list: list[str], epoch_n: int, patience_n: int, trial_n: int, n_batch_size: int, threaded_status: bool):
    # for dir_name, model in [("SimpleCNN", tmodels.SimpleCNNNetwork), ("CNN", tmodels.CNNNetwork), ("FNN", tmodels.FNNModel), ("RNN", tmodels.RNNModel), ("GRU", tmodels.GRUModel), ("LSTM", tmodels.LSTMModel), ("Attention", tmodels.AttentionModel), ("YamNet", tmodels.YamNetHeadModel)]:
    # for dir_name, model in [("SimpleCNN", tmodels.SimpleCNNNetwork), ("CNN", tmodels.CNNNetwork), ("FNN", tmodels.FNNModel), ("RNN", tmodels.RNNModel), ("GRU", tmodels.GRUModel), ("LSTM", tmodels.LSTMModel), ("YamNet", tmodels.YamNetHeadModel)]:
    for dir_name, model in [("YamNet", tmodels.YamNetHeadModel)]:
        intensity_label_test(avoid_list, epoch_n, patience_n, trial_n, dir_name, model, n_batch_size, threaded_status)


def intensity_label_test(avoid_list: list[str], epoch_n: int, patience_n: int, trial_n: int, dir_name: str, model: tmodels, n_batch_size: int, threaded_status: bool):
    combo_list = []
    for k in range(3, len(INTENSITY_LABELS) + 1):
        combo_list.extend(list(combinations(INTENSITY_LABELS, k)))

    for inten_set in tqdm(combo_list, desc=f"Intensity Sets Trained (k>={MIN_INTENSITIES})"):
        included = list(inten_set)
        excluded = [i for i in INTENSITY_LABELS if i not in included]

        print(f"{'INTENSITIES USED:':<18}", end="")
        for intensity in included:
            print(f"{intensity:<10}", end="")
        print()

        set_name = "-".join(I_CODES[i] for i in included)

        if set_name in avoid_list:
            print("already completed!")
            continue

        DATASET_PATH = ROOT_DIR / "datasets" / "categories" / "intensity_combinations" / "norm" / f"data_n_4_{set_name}.xlsx"
        OPTUNA_DB_NAME = f"optuna_intensity_simple"

        pdata = load_data('i', DATASET_PATH, enable_threads=threaded_status, batch_size=n_batch_size)
        intentest = test_gen(dir_name, OPTUNA_DB_NAME, model, n_batch_size, pdata, f"_{set_name}")
        test_run(intentest, epoch_n, patience_n, trial_n)

        width = shutil.get_terminal_size(fallback=(140, 1)).columns
        print(('=' * width + '\n') * 5)


def batch_test(type: Literal['emotion', 'emo', 'e', 'intensity', 'inten' , 'i', 'both', 'b'], epoch_n: int, patience_n: int, trial_n: int, n_batch_size: int, db_path: Path, db_name: str, threaded_status: bool):
    tests = multi_preprocess(type, n_batch_size, db_path, db_name, threaded_status)
    for t in tests:
        test_run(t, epoch_n, patience_n, trial_n)


def all_batch_tests(type: Literal['emotion', 'emo', 'e', 'intensity', 'inten' , 'i', 'both', 'b'], batch_configs: list[tuple[int, int, int, int]], db_path: Path, db_name: str, threaded_status: bool):
    """
    batch_configs: list of (batch_size, epoch_n, patience_n, trial_n)
    """
    for bs, en, pn, tn in batch_configs:
        batch_test(type, en, pn, tn, bs, db_path, db_name, threaded_status)


def all_batch_emotion_label_tests(test_type: Literal['emotion', 'emo', 'e'], avoid_list: list[str], batch_configs: list[tuple[int, int, int, int]], threaded_status: bool):
    """
    batch_configs: list of (batch_size, epoch_n, patience_n, trial_n)
    """
    for bs, en, pn, tn in batch_configs:
        all_emotion_label_test(avoid_list, en, pn, tn, bs, threaded_status)

def all_batch_intensity_label_tests(test_type: Literal['intensity', 'inten' , 'i'], avoid_list: list[str], batch_configs: list[tuple[int, int, int, int]], threaded_status: bool):
    """
    batch_configs: list of (batch_size, epoch_n, patience_n, trial_n)
    """
    for bs, en, pn, tn in batch_configs:
        all_intensity_label_test(avoid_list, en, pn, tn, bs, threaded_status)

def run_training(model_type: tmodels, 
                 test_type: Literal['emotion', 'emo', 'e', 'intensity', 'inten' , 'i'], 
                 n_batch_size: int, 
                 db_path: Path, 
                 threaded_status: bool, 
                 epoch_n: int, 
                 optimizer_type: pt.optim.Adam | pt.optim.AdamW, 
                 hidden_dim: int, 
                 dropout_p: float, 
                 label_smoothing: float,
                 lr: float,
                 weight_decay: float, 
                 early_stop: bool | None = None,
                 early_stop_patience: int | None = None,
                 hard_early_stop: bool | None = None,
                 hard_early_stop_loss_lim: float | None = None,
                 hard_early_stop_epoch_lim: int | None = None,
                 grad_clip_norm = None, 
                 initial_state: dict | None = None,
                ) -> ToneAITrainingResults:
    
    pdata = load_data(test_type, db_path, enable_threads = threaded_status, batch_size = n_batch_size)

    labels_used = EMOTION_LABELS if test_type in  ['e' , 'emotion'] else INTENSITY_LABELS if test_type in  ['i' , 'intensity'] else None 
    model = model_type(label_num=len(labels_used), hidden_dim=hidden_dim, dropout_p=dropout_p).to(pdata.device)
    loss_fn = pt.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    # Used in warm training
    if initial_state is not None:
        model.load_state_dict(initial_state)
    
    optimizer = optimizer_type(model.parameters(), lr=lr, weight_decay=weight_decay)
        
    train_header(pdata.train_dataloader, pdata.val_dataloader, pdata.test_dataloader, early_stop_patience)
    return train(
        model,
        pdata.device,
        pdata.train_dataloader,
        pdata.val_dataloader,
        pdata.test_dataloader,
        loss_fn,
        optimizer,
        epoch_n,
        metric_loader = pdata.metrics,
        batch_size = pdata.batch_size,
        early_stop = early_stop,
        early_stop_patience = early_stop_patience,
        hard_early_stop = hard_early_stop,
        hard_early_stop_loss_lim = hard_early_stop_loss_lim,
        hard_early_stop_epoch_lim = hard_early_stop_epoch_lim,
        grad_clip_norm = grad_clip_norm,
        return_model = True
    )
    
def save_model(model_type: Literal['e', 'emotion', 'i', 'intensity'], state_dict, mname, bs, ds, f1, loss):
    model_str_prefix = "emo" if model_type in ['e', 'emotion'] else "inten" if model_type in ['i', 'intensity'] else exec('raise ValueError("[!] Use proper model_type! ["e", "emotion", "i", "intensity"]")')
    fname = MODELS_DIR / f"{model_str_prefix}-{mname}-b{bs}-{ds}-f1={f1:.4f}-loss={loss:.4f}.pt"
    pt.save(state_dict, fname)
    print(f"  -> Saved: {fname.name}")
    return fname
