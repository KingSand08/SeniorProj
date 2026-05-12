import sys
from pathlib import Path
import torch as pt

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai.ml.run import run_training, save_model
import toneai.ml.models as tmodels


OPTIMIZER_MAP = {"Adam": pt.optim.Adam, "AdamW": pt.optim.AdamW, "SGD": pt.optim.SGD}

run_config = {"model_type": tmodels.CNNNetwork,
              "batch_size": 50,
              "normal_type": '_n_1',
               "dataset_path": "emotion_combinations/norm",
               "dataset_class": "no_neutral", 
               "dataset_class_path": "_joy-tru-fea-sur-sad-dis-ang-ant", 
               "lr": 0.0007848198194330564,
               "weight_decay": 0.00040679084943595444,
               "dropout_p": 0.04424625102595975, 
               "hidden_dim": 256,
               "label_smoothing": 0.038867728968948204, 
               "optimizer": OPTIMIZER_MAP["Adam"],
             }
            

emotion_dataset_path = (
    ROOT_DIR
    / "datasets"
    / "categories"
    / run_config["dataset_path"]
    / f"data{run_config['normal_type']}{run_config['dataset_class_path']}.xlsx"
)

print(f"Using Dataset: {emotion_dataset_path}")
df_check = pd.read_excel(intensity_dataset_path, skiprows=[0])
print(f"Spreadsheet rows: {len(df_check)}")
print(df_check.iloc[:, 12:15].sum())


try:
    emotion_model = run_training(
        model_type                = run_config["model_type"],
        test_type                 = 'e',
        n_batch_size              = run_config["batch_size"],
        db_path                   = emotion_dataset_path,
        threaded_status           = False,
        epoch_n                   = 100,
        optimizer_type            = run_config["optimizer"],
        hidden_dim                = run_config["hidden_dim"],
        dropout_p                 = run_config["dropout_p"],
        label_smoothing           = run_config["label_smoothing"],
        lr                        = run_config["lr"],
        weight_decay              = run_config["weight_decay"],
        early_stop                = True,
        early_stop_patience       = 20,
        # hard_early_stop           = True,
        # hard_early_stop_loss_lim  = 3.2,
        # hard_early_stop_epoch_lim = 12,
    )
    
    best_state = emotion_model.get_best_model_state_dict()
    test_metrics = emotion_model.get_test_metrics()

    save_model(
        model_type="e",
        state_dict=best_state,
        mname=run_config["model_type"].__name__.lower(),
        bs=run_config["batch_size"],
        ds=run_config["dataset_class"],
        f1=test_metrics["f1_score"],
        loss=test_metrics["crossentropy_loss"],
    )
    
    
except Exception as e:
    print("[!] Sorry saving your model failed!")
