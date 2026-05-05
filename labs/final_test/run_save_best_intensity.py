"""Warm-start sequential training for ToneAI intensity classification.
 
Runs multiple training trials per model configuration using best hyperparameters
found from prior Optuna searches. Between trials, the best model state is passed
through shrink-and-perturb (Ash & Adams, NeurIPS 2020) before being used to
initialize the next trial. The best model across all trials and configs is saved
to ``./models/``.
 
Usage:
    cd ~/shared/Programs/Uni/ToneAI/labs/final_test
    PYTHONUNBUFFERED=1 python -u run_save_best_intensity.py 2>&1 | tee training_log-warm_intensity.txt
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

]


def save_model(state_dict, mname, bs, ds, f1, loss):
    fname = MODELS_DIR / f"inten_{mname}_b{bs}_{ds}_f1={f1:.4f}_loss={loss:.4f}.pt"
    pt.save(state_dict, fname)
    print(f"  -> Saved: {fname.name}")
    return fname


# Track best across ALL configs
global_best_f1   = -1.0
global_best_info = None

for model_type, batch_size, n_trials, dataset_suffix, params in BEST_CONFIGS:
    dataset_path = (
        ROOT_DIR / "datasets" / "categories" / "data_n_4.xlsx"
    )

    width = shutil.get_terminal_size(fallback=(140, 1)).columns
    print('^' * width)
    print(f"  Test Type:  INTENSITY")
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
                test_type                 = 'i',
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
    fname = MODELS_DIR / f"inten_BEST_{mname}_b{bs}_{ds}_f1={f1:.4f}_loss={loss:.4f}.pt"
    pt.save(state, fname)
    print(f"\n✅ Global best model saved: {fname.name}")
else:
    print("\n❌ No successful trials completed.")