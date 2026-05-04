from pathlib import Path
import sys
import shutil
import torch as pt
ROOT_DIR = Path.cwd().resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.run import run_training
import toneai.ml.models as tmodels

MODELS = [tmodels.CNNNetwork, tmodels.LSTMModel, tmodels.GRUModel]
BATCH_CONFIGS = [(128, 200), (75, 150), (50, 100), (25, 50)]
DB_PATH = ROOT_DIR / "datasets" / "categories" / "data_n_1.xlsx"
MODELS_DIR = Path("../../models")
MODELS_DIR.mkdir(exist_ok=True)

for model_type in MODELS:
    best_result = None
    best_f1 = -1.0

    for batch_size, trial_n in BATCH_CONFIGS:
        for trial in range(trial_n):
            try:
                width = shutil.get_terminal_size(fallback=(140, 1)).columns
                print('^' * width)
                print(f"  Test Type:    INTENSITY")
                print(f"  Model:        {model_type.__name__}")
                print(f"  Batch Size:   {batch_size}  |  Trial: {trial+1}/{trial_n}")
                print('V' * width)

                result = run_training(
                    model_type     = model_type,
                    test_type      = 'i',
                    n_batch_size   = batch_size,
                    db_path        = DB_PATH,
                    threaded_status= False,
                    epoch_n        = 100,
                    optimizer_type = pt.optim.Adam,
                    hidden_dim     = 128,
                    dropout_p      = 0.3,
                    label_smoothing= 0.05,
                    lr             = 1e-4 * batch_size,
                    weight_decay   = 1e-5,
                    early_stop     = True,
                    early_stop_patience = 4,
                    hard_early_stop= True,
                    hard_early_stop_loss_lim = 2.1,
                    hard_early_stop_epoch_lim= 4,
                )
                test_f1   = result.get_test_metrics()['f1_score']
                test_loss = result.get_test_metrics()['crossentropy_loss']
                print(f"[{model_type.__name__}] b={batch_size} trial={trial} f1={test_f1:.4f} loss={test_loss:.4f}")

                if test_f1 > best_f1:
                    best_f1     = test_f1
                    best_result = (result, test_f1, test_loss, batch_size)

            except Exception as e:
                print(f"[{model_type.__name__}] b={batch_size} trial={trial} ERROR: {e}")
                if best_result is not None:
                    r, f1, loss, bs = best_result
                    fname = MODELS_DIR / f"{model_type.__name__}_b{bs}_emo_f1={f1:.4f}_loss={loss:.4f}.pt"
                    pt.save(r.get_best_model_state_dict(), fname)
                    print(f"  -> Saved best so far: {fname.name}")
                continue

    if best_result is not None:
        r, f1, loss, bs = best_result
        fname = MODELS_DIR / f"{model_type.__name__}_b{bs}_emo_f1={f1:.4f}_loss={loss:.4f}.pt"
        pt.save(r.get_best_model_state_dict(), fname)
        print(f"[{model_type.__name__}] Final best saved: {fname.name}")