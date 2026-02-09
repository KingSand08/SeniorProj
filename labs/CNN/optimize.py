import torch as pt
from torch import nn
from torchsummary import summary
from ignite.metrics import ConfusionMatrix

import optuna
import logging
import sys

from cnn_model import CNNNetwork, train_epoch
import config as cfg
from config import device


optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))

EMOTION_OPTUNA_EPOCHS = cfg.OPTIMIZE_EPOCHES

def emotion_objective(trial: optuna.Trial):
    pt.manual_seed(42)
    if device == "cuda":
        pt.cuda.manual_seed_all(42)
    
    # Suggest values of the hyperparameters using a trial object.
    lr = trial.suggest_float("lr", 1e-6, 1e-4, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True)
    dropout_p = trial.suggest_float("dropout_p", 0.0, 0.5)
    hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
    label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.1)

    model = CNNNetwork(label_num=cfg.EMOTION_CLASSES, hidden_dim=hidden_dim, dropout_p=dropout_p).to(device)
    loss_fn_trial = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    opt_name = trial.suggest_categorical("optimizer", ["Adam", "AdamW", "SGD"])
    if opt_name == "SGD":
        momentum = trial.suggest_float("momentum", 0.0, 0.95)
        optimizer = pt.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    elif opt_name == "AdamW":
        optimizer = pt.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = pt.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    run_config = {
        "trail.number": trial.number,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout_p": dropout_p,
        "hidden_dim": hidden_dim,
        "label_smoothing": label_smoothing,
        "optimizer": opt_name,
    }

    log_path = f"./optuna/emotion/test-{trial.number}.log"
    print("===================================================================================================")
    print(f" >> Trial {trial.number}:")
    print("===================================================================================================")
    _, summary = train_epoch(
        model=model,
        dataloader=emotion_train_dataloader,
        dataloader_val=emotion_val_dataloader,
        loss_fn=loss_fn_trial,
        optimizer=optimizer,
        device=device,
        epochs=EMOTION_OPTUNA_EPOCHS,
        metrics=emotion_metrics,
        early_stop_patience=3,
        log_path=log_path,
        run_config=run_config,
        train_num = trial.number,
        class_names=cfg.EMOTION_LABELS,
    )
    trial.set_user_attr("best_epoch", summary["best_epoch"])
    trial.set_user_attr("best_val_acc", summary["best_val_acc"])
    trial.set_user_attr("best_val_precision", summary["best_val_precision"])
    trial.set_user_attr("best_val_f1", summary["best_val_f1"])
    trial.set_user_attr("best_val_recall", summary["best_val_recall"])
    trial.set_user_attr("best_val_loss", summary["best_val_loss"])
    trial.set_user_attr("best_train_acc", summary["best_train_acc"])
    trial.set_user_attr("best_train_precision", summary["best_train_precision"])
    trial.set_user_attr("best_train_f1", summary["best_train_f1"])
    trial.set_user_attr("best_train_recall", summary["best_train_recall"])
    trial.set_user_attr("best_train_loss", summary["best_train_loss"])

    print("===================================================================================================")

    # Optuna objectives: (min val_loss, max val_f1)
    return summary["best_val_loss"], summary["best_val_f1"]

emotion_study_name = "optuna_emotion_cnn"
emotion_storage_name = "sqlite:///optuna_emotion.db"
study = optuna.create_study(
    study_name=emotion_study_name,
    storage=emotion_storage_name,
    load_if_exists=True,
    directions=["minimize", "maximize"],
    sampler=optuna.samplers.TPESampler(seed=42),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
)
