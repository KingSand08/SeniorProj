import sys
from pathlib import Path
import torch as pt

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai_config import seed_everything
from toneai.ml.run import run_training, save_model
import toneai.ml.models as tmodels


OPTIMIZER_MAP = {"Adam": pt.optim.Adam, "AdamW": pt.optim.AdamW, "SGD": pt.optim.SGD}

run_config = {"model_type": tmodels.LSTMModel,
              "batch_size": 1,
              "normal_type": '_n_4',
               "dataset_path": "",
               "dataset_class": "", 
               "dataset_class_path": "", 
               "lr": 0.00009970682275036454,
               "weight_decay": 0.000043283448914488074,
               "dropout_p": 0.18426141560963344, 
               "hidden_dim": 256,
               "label_smoothing": 0.02164598682149456, 
               "optimizer": OPTIMIZER_MAP["AdamW"],
             }
            
intensity_dataset_path = (
    ROOT_DIR
    / "datasets"
    / "categories"
    / run_config["dataset_path"]
    / f"data{run_config['normal_type']}{run_config['dataset_class_path']}.xlsx"
)

print(f"Using Dataset: {intensity_dataset_path}")
df_check = pd.read_excel(intensity_dataset_path, skiprows=[0])
print(f"Spreadsheet rows: {len(df_check)}")
print(df_check.iloc[:, 12:15].sum())


try:    
    intensity_model = run_training(
        model_type                = run_config["model_type"],
        test_type                 = 'i',
        n_batch_size              = run_config["batch_size"],
        db_path                   = intensity_dataset_path,
        threaded_status           = False,
        epoch_n                   = 80,
        optimizer_type            = run_config["optimizer"],
        hidden_dim                = run_config["hidden_dim"],
        dropout_p                 = run_config["dropout_p"],
        label_smoothing           = run_config["label_smoothing"],
        lr                        = run_config["lr"],
        weight_decay              = run_config["weight_decay"],
        early_stop                = True,
        early_stop_patience       = 4,
        # hard_early_stop           = True,
        # hard_early_stop_loss_lim  = 3.2,
        # hard_early_stop_epoch_lim = 12,
    )
    
    
    best_state = intensity_model.get_best_model_state_dict()
    test_metrics = intensity_model.get_test_metrics()

    save_model(
        model_type="i",
        state_dict=best_state,
        mname=run_config["model_type"].__name__.lower(),
        bs=run_config["batch_size"],
        ds=run_config["dataset_class"],
        f1=test_metrics["f1_score"],
        loss=test_metrics["crossentropy_loss"],
    )

except Exception as e:
    print("[!] Sorry saving your model failed!")
