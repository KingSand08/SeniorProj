"""Warm-start sequential training for ToneAI emotion classification.
 
Runs multiple training trials per model configuration using best hyperparameters
found from prior Optuna searches. Between trials, the best model state is passed
through shrink-and-perturb (Ash & Adams, NeurIPS 2020) before being used to
initialize the next trial. The best model across all trials and configs is saved
to ``./models/``.
 
Usage:
    cd ~/shared/Programs/Uni/ToneAI/labs/final_test
    PYTHONUNBUFFERED=1 python -u run_save_best_emotion.py 2>&1 | tee training_log-warm_emotion.txt
"""

import shutil
import sys
from pathlib import Path
import torch as pt

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.run import run_training, shrink_perturb
import toneai.ml.models as tmodels

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

OPTIMIZER_MAP = {"Adam": pt.optim.Adam, "AdamW": pt.optim.AdamW, "SGD": pt.optim.SGD}

# Best params from Optuna search, ordered by expected performance
# Format: (model_type, batch_size, n_trials, dataset_suffix, params)
BEST_CONFIGS = [
    # CNN
    (tmodels.CNNNetwork, 50, 200, "joy-tru-fea-sur-sad-dis-ang-ant", {
        "lr": 0.0007848198194330564, "weight_decay": 0.00040679084943595444,
        "dropout_p": 0.04424625102595975, "hidden_dim": 256,
        "label_smoothing": 0.038867728968948204, "optimizer": "AdamW",
    }),
    (tmodels.CNNNetwork, 75, 150, "joy-tru-fea-sur-sad-dis-ang-ant", {
        "lr": 0.0008008112032111012, "weight_decay": 9.163741808778777e-06,
        "dropout_p": 0.023225206359998862, "hidden_dim": 64,
        "label_smoothing": 0.09488855372533334, "optimizer": "Adam",
    }),
    (tmodels.CNNNetwork, 128, 100, "neu-joy-tru-fea-sur-sad-dis-ang", {
        "lr": 0.0021030252147181674, "weight_decay": 1.2613656979213563e-08,
        "dropout_p": 0.4000338953576039, "hidden_dim": 128,
        "label_smoothing": 0.06818596066269368, "optimizer": "Adam",
    }),
    (tmodels.CNNNetwork, 25, 50, "joy-tru-fea-sur-sad-dis-ang-ant", {
        "lr": 0.00014028791038336262, "weight_decay": 0.0005669849511478851,
        "dropout_p": 0.36599697090570255, "hidden_dim": 64,
        "label_smoothing": 0.005808361216819946, "optimizer": "Adam",
    }),
    # LSTM
    (tmodels.LSTMModel, 25, 200, "joy-tru-fea-sur-sad-dis-ang-ant", {
        "lr": 0.001695180508878106, "weight_decay": 0.00093858235746442,
        "dropout_p": 0.13113568940667686, "hidden_dim": 256,
        "label_smoothing": 0.05732909776512292, "optimizer": "AdamW",
    }),
    (tmodels.LSTMModel, 75, 150, "joy-tru-fea-sur-sad-dis-ang-ant", {
        "lr": 0.001323297576253615, "weight_decay": 4.5132576220089375e-07,
        "dropout_p": 0.03177917514301182, "hidden_dim": 256,
        "label_smoothing": 0.06375574713552132, "optimizer": "Adam",
    }),
    (tmodels.LSTMModel, 128, 100, "neu-joy-tru-fea-sur-sad-dis-ang", {
        "lr": 0.004005092337004378, "weight_decay": 6.687019041719164e-07,
        "dropout_p": 0.0926298696920422, "hidden_dim": 256,
        "label_smoothing": 0.0663790151629478, "optimizer": "Adam",
    }),
    (tmodels.LSTMModel, 50, 50, "joy-tru-fea-sur-sad-dis-ang-ant", {
        "lr": 0.0007848198194330564, "weight_decay": 0.00040679084943595444,
        "dropout_p": 0.04424625102595975, "hidden_dim": 256,
        "label_smoothing": 0.038867728968948204, "optimizer": "AdamW",
    }),
    # GRU
    (tmodels.GRUModel, 75, 200, "joy-tru-fea-sur-sad-dis-ang-ant", {
        "lr": 0.001323297576253615, "weight_decay": 4.5132576220089375e-07,
        "dropout_p": 0.03177917514301182, "hidden_dim": 256,
        "label_smoothing": 0.06375574713552132, "optimizer": "Adam",
    }),
    (tmodels.GRUModel, 50, 150, "joy-tru-fea-sur-sad-dis-ang-ant", {
        "lr": 0.0008821983841690772, "weight_decay": 4.5132576220089375e-07,
        "dropout_p": 0.03177917514301182, "hidden_dim": 256,
        "label_smoothing": 0.06375574713552132, "optimizer": "Adam",
    }),
    (tmodels.GRUModel, 128, 100, "neu-joy-tru-fea-sur-sad-dis-ang", {
        "lr": 0.002298606378361318, "weight_decay": 4.129541152863369e-05,
        "dropout_p": 0.12347078906263526, "hidden_dim": 128,
        "label_smoothing": 0.03258175409269707, "optimizer": "Adam",
    }),
    (tmodels.GRUModel, 25, 50, "joy-tru-fea-sur-sad-dis-ang-ant", {
        "lr": 0.001203345244031801, "weight_decay": 7.084431124509039e-07,
        "dropout_p": 0.1673975881116181, "hidden_dim": 256,
        "label_smoothing": 0.07183803821417525, "optimizer": "Adam",
    }),
]


def save_model(state_dict, mname, bs, ds, f1, loss):
    fname = MODELS_DIR / f"{mname}_b{bs}_{ds}_emo_f1={f1:.4f}_loss={loss:.4f}.pt"
    pt.save(state_dict, fname)
    print(f"  -> Saved: {fname.name}")
    return fname


# Track best across ALL configs
global_best_f1   = -1.0
global_best_info = None

for model_type, batch_size, n_trials, dataset_suffix, params in BEST_CONFIGS:
    dataset_path = (
        ROOT_DIR / "datasets" / "categories" / "emotion_combinations"
        / "norm" / f"data_n_1_{dataset_suffix}.xlsx"
    )

    width = shutil.get_terminal_size(fallback=(140, 1)).columns
    print('^' * width)
    print(f"  Test Type:  EMOTION")
    print(f"  Model:      {model_type.__name__}")
    print(f"  Dataset:    {dataset_suffix}")
    print(f"  Batch:      {batch_size}  |  Trials: {n_trials}")
    print(f"  lr={params['lr']:.2e}  wd={params['weight_decay']:.2e}  "
          f"dropout={params['dropout_p']:.3f}  hidden={params['hidden_dim']}  "
          f"opt={params['optimizer']}")
    print('V' * width)

    # Warm-start state — carries best weights forward between trials
    warm_state   = None
    config_best_f1   = -1.0
    config_best_info = None

    for trial in range(n_trials):
        try:
            result = run_training(
                model_type                = model_type,
                test_type                 = 'e',
                n_batch_size              = batch_size,
                db_path                   = dataset_path,
                threaded_status           = False,
                epoch_n                   = 100,
                optimizer_type            = OPTIMIZER_MAP[params["optimizer"]],
                hidden_dim                = params["hidden_dim"],
                dropout_p                 = params["dropout_p"],
                label_smoothing           = params["label_smoothing"],
                lr                        = params["lr"],
                weight_decay              = params["weight_decay"],
                early_stop                = True,
                early_stop_patience       = batch_size + 4,
                hard_early_stop           = True,
                hard_early_stop_loss_lim  = 3.2,
                hard_early_stop_epoch_lim = 12,
                initial_state             = warm_state,
            )

            test_f1   = result.get_test_metrics()['f1_score']
            test_loss = result.get_test_metrics()['crossentropy_loss']
            state     = result.get_best_model_state_dict()

            print(f"[{model_type.__name__}] b={batch_size} "
                  f"trial={trial+1}/{n_trials} "
                  f"f1={test_f1:.4f} loss={test_loss:.4f}")

            # Always warm-start next trial from the best state seen so far
            if test_f1 > config_best_f1:
                config_best_f1   = test_f1
                config_best_info = (state, model_type.__name__, test_f1, test_loss, batch_size, dataset_suffix)
                # carry forward
                warm_state = shrink_perturb(state, lamda=0.5, sigma=0.01)

            if test_f1 > global_best_f1:
                global_best_f1   = test_f1
                global_best_info = config_best_info

        except Exception as e:
            print(f"[{model_type.__name__}] b={batch_size} "
                  f"trial={trial+1}/{n_trials} ERROR: {e}")
            # Save best so far on error and keep going
            if config_best_info is not None:
                save_model(*config_best_info)
            continue

    # Save best for this config
    if config_best_info is not None:
        save_model(*config_best_info)
        print(f"[{model_type.__name__}] Config best: f1={config_best_f1:.4f}")

# Save global best
if global_best_info is not None:
    state, mname, f1, loss, bs, ds = global_best_info
    fname = MODELS_DIR / f"emot_BEST_{mname}_b{bs}_{ds}_f1={f1:.4f}_loss={loss:.4f}.pt"
    pt.save(state, fname)
    print(f"\n✅ Global best model saved: {fname.name}")
else:
    print("\n❌ No successful trials completed.")